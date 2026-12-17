from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch
from safetensors import safe_open

from ideogram46_trainer.checkpoint import save_lora
from ideogram46_trainer.cli import parser
from ideogram46_trainer.gui import project
from ideogram46_trainer.output import LoraOutput
from ideogram46_trainer.verify import verified_output


class OutputTests(unittest.TestCase):
    def test_full_ideogram_destination_after_verification(self):
        run = Path(self.enterContext(TemporaryDirectory())) / "example-run"
        candidate = run / "staging/dit_bf16-00000120.safetensors"
        run.mkdir()
        self.assertEqual(verified_output(candidate), Path("exports/example-run") / candidate.name)
        expected = Path("output/ideogram4.6/example/finetuning/example_steps_0000000120.safetensors")
        self.assertEqual(verified_output(candidate, "example"), expected)
        (run / "config.json").write_text('{"output_name": "example"}')
        self.assertEqual(verified_output(candidate), expected)
        with self.assertRaises(ValueError):
            verified_output(candidate, "../wrong")
        lora = candidate.with_name("lora-00000120.safetensors")
        self.assertEqual(verified_output(lora), Path("exports/example-run") / lora.name)

    def test_same_dataset_is_independent_per_model(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        with patch("krea2.project.ROOT", root), patch("minimax_h3.project.ROOT", root), patch.object(project, "OUTPUT", root / "output"):
            from krea2 import project as krea
            from minimax_h3 import project as h3

            for by_epoch, unit in ((True, "epoch"), (False, "steps")):
                cfg = dict(data="dataset/example", include=[], lora_by_epoch=by_epoch)
                for model, out in (("ideogram4.6", project.lora_output(cfg)),
                                   ("krea2", krea.output(dict(cfg, full=False))),
                                   ("minimax_h3", h3.output(cfg))):
                    path = root / "output" / model / "example/lora" / f"example_{unit}_0000000005.safetensors"
                    self.assertEqual(out.file(5), path)
                    self.assertIsNone(out.conflict([5]))
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                    self.assertEqual(out.conflict([5]), path)

    def test_desktop_passes_epoch_settings_to_cli(self):
        models = Path(self.enterContext(TemporaryDirectory()))
        for weight in (project.QWEN, project.VAE):
            (models / weight).touch()
        cfg = dict(project.defaults(), models=str(models), data="dataset/personaje", epochs=True, steps=50,
                   save_epochs=True, save=5, lora_every=10)
        command = project.train_command(cfg, [{"person": "personaje"}], "demo", Path("control"))
        args = parser().parse_args(command[4:])
        self.assertEqual((args.epochs, args.save_every_epochs, args.lora_every_epochs), (50, 5, 10))
        self.assertEqual(args.output_name, "personaje")
        self.assertFalse(args.stage_every_save)
        cfg.update(lora_by_epoch=False, lora_every=50000)
        command = project.train_command(cfg, [{"person": "personaje"}], "demo", Path("control"))
        args = parser().parse_args(command[4:])
        self.assertEqual((args.lora_every_steps, args.lora_every_epochs), (50000, 0))
        self.assertEqual(args.save_every_epochs, 5)

    def test_epoch_files_only_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            output = LoraOutput(Path(tmp) / "output", "personaje")
            worker = SimpleNamespace(world=1)
            prefix = "lora_unet_layers_0_attention_qkv"
            tensors = {prefix + ".alpha": torch.tensor(2.),
                       prefix + ".lora_down.weight": torch.ones(2, 4, dtype=torch.bfloat16),
                       prefix + ".lora_up.weight": torch.ones(12, 2, dtype=torch.bfloat16)}
            with patch("ideogram46_trainer.checkpoint.export_weights", return_value=tensors):
                self.assertIsNone(output.conflict(range(10, 51, 10)))
                save_lora(output, None, worker, 90, 10)
                save_lora(output, None, worker, 180, 20)
                self.assertEqual(output.conflict(range(20, 21)), output.file(20))
                self.assertIsNone(output.conflict(range(30, 51, 10)))
                with self.assertRaises(FileExistsError):
                    save_lora(output, None, worker, 999, 10)
                with safe_open(output.file(10), framework="pt") as src:
                    self.assertEqual(src.metadata()["epoch"], "10")
                    self.assertEqual(src.metadata()["step"], "90")
                    self.assertEqual(set(src.keys()), tensors.keys())
                tensors[prefix + ".alpha"] = torch.tensor(float("inf"))
                with self.assertRaises(ValueError):
                    save_lora(output, None, worker, 270, 30)
            self.assertEqual(list(output.root.iterdir()), [output.folder.parent])
            self.assertEqual(list(output.folder.parent.iterdir()), [output.folder])
            self.assertEqual(sorted(p.name for p in output.folder.iterdir()),
                             ["personaje_epoch_0000000010.safetensors", "personaje_epoch_0000000020.safetensors"])

    def test_step_files_and_epoch_files_coexist(self):
        with TemporaryDirectory() as tmp:
            steps = LoraOutput(Path(tmp), "personaje", by_epoch=False)
            epochs = LoraOutput(Path(tmp), "personaje")
            worker = SimpleNamespace(world=1)
            tensors = {"test": torch.ones(1)}
            with patch("ideogram46_trainer.checkpoint.export_weights", return_value=tensors):
                save_lora(steps, None, worker, 50000, 20)
                self.assertEqual(steps.file(50000).name, "personaje_steps_0000050000.safetensors")
                self.assertEqual(steps.conflict(range(50000, 50001)), steps.file(50000))
                self.assertIsNone(epochs.conflict(range(50000, 50001)))
                save_lora(epochs, None, worker, 50000, 50000)
                with self.assertRaises(FileExistsError):
                    save_lora(steps, None, worker, 50000, 20)
            with safe_open(steps.file(50000), framework="pt") as src:
                self.assertEqual(src.metadata()["step"], "50000")
            self.assertEqual(set(steps.folder.iterdir()), {steps.file(50000), epochs.file(50000)})

    def test_folder_is_one_component(self):
        for name in ("", ".", "..", "../wrong", "a\\b", "D:tmp", "NUL"):
            with self.assertRaises(ValueError):
                LoraOutput(Path("output"), name)
