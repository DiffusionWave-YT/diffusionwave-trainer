import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from ideogram46_trainer.encoders import (FluxEncoder, QwenText, TAPS, caption_ids, ideogram_latent,
                                        tokenizer, rotate_half)
from ideogram46_trainer.formats import FORMAT
from ideogram46_trainer.gui import project as pr
from ideogram46_trainer.verify import apply_lora, validate_lora


class StandaloneTests(unittest.TestCase):
    def test_profile_migration_and_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            profile = folder / "old.toml"
            profile.write_text('python = "old"\ncomfy = "old"\ncomfy_python = "old"\nrank = 24')
            cfg = pr.read(profile)
            self.assertEqual(cfg["rank"], 24)
            self.assertFalse({"python", "comfy", "comfy_python"}.intersection(cfg))
            cfg.update(models=tmp, cache=tmp, atol="0", rtol="0")
            for filename in (pr.QWEN, pr.VAE):
                (folder / filename).touch()
            with patch.object(pr, "LOCAL", folder):
                commands = [pr.prepare_command(cfg, []), pr.verify_command(cfg, folder / "candidate"),
                            pr.train_command(cfg, [{}], "demo", folder / "control")]
            for cmd, module in zip(commands, ("prepare", "verify", "cli"), strict=True):
                self.assertEqual(cmd[:4], [pr.ENGINE, "-u", "-m", "ideogram46_trainer." + module])
                self.assertNotIn("--comfy", cmd)
            index = folder / "old.json"
            index.write_text(json.dumps(dict(format="ideogram46-native-v1", examples=[], geometry=pr.NATIVE)))
            self.assertFalse(pr.cache_valid(index, 0))
            self.assertNotEqual(FORMAT, "ideogram46-native-v1")

    def test_tokenizer_and_reference_suffix(self):
        codec = tokenizer()
        expected = [151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198]
        self.assertEqual(caption_ids(codec, "Hello", False), expected)
        self.assertEqual(caption_ids(codec, "Hello", True), expected[:-3])
        self.assertEqual(caption_ids(codec, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n", True),
                         expected[:-3])
        with self.assertRaises(ValueError):
            caption_ids(codec, "<|im_start|>user\nHello", True)

    def test_encoder_shapes_only(self):
        with torch.device("meta"):
            qwen, vae = QwenText(), FluxEncoder()
            self.assertEqual(len(qwen.state_dict()), 397)
            self.assertEqual(len(vae.state_dict()), 110)
            self.assertEqual(TAPS, (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35))
            self.assertEqual(qwen([1, 2, 3]).shape, (3, 53248))
            self.assertEqual(vae(torch.empty((1, 48, 80, 3))).shape, (1, 128, 3, 5))

    def test_rotary_and_latent_conventions(self):
        values = torch.tensor([[1., 2., 3., 4.]])
        self.assertEqual(rotate_half(values, 0., 1.).tolist(), [[-3., -4., 1., 2.]])
        bn = nn.BatchNorm2d(128, affine=False)
        z = torch.arange(128.).view(1, 32, 2, 2)
        out = ideogram_latent(z, bn).flatten()
        self.assertEqual(len(out), 128)
        self.assertAlmostEqual(out[0].item(), -0.053351695)
        self.assertAlmostEqual(out[2].item(), 2 * 1.0847897 / (1.0001 ** .5) - .057423481, places=5)

    def test_export_maps_and_rejects_bad_lora(self):
        layer = nn.Linear(2, 3, bias=False, dtype=torch.bfloat16)
        prefix = "lora_unet_layers_0_attention_o"
        weights = {prefix + ".lora_down.weight": torch.ones(1, 2, dtype=torch.bfloat16),
                   prefix + ".lora_up.weight": torch.ones(3, 1, dtype=torch.bfloat16),
                   prefix + ".alpha": torch.tensor(2.)}
        cfg = dict(rank=1, alpha=2., targets=[prefix])
        with patch("ideogram46_trainer.verify.projections", return_value=[(prefix, nn.Sequential(layer), "0")]):
            layers = validate_lora(None, weights, cfg)
            with torch.no_grad():
                layer.weight.zero_()
                apply_lora(layers, weights)
            self.assertTrue((layer.weight == 2).all())
            with self.assertRaises(ValueError):
                validate_lora(None, weights, dict(cfg, rank=2))
            with self.assertRaises(ValueError):
                validate_lora(None, dict(weights, other=torch.zeros(1)), cfg)
            weights[prefix + ".alpha"] = torch.tensor(float("nan"))
            with self.assertRaises(ValueError):
                validate_lora(None, weights, cfg)
