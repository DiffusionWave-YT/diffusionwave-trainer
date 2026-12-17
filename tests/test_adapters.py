from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from ideogram46_trainer import adapters, runtime
from ideogram46_trainer.checkpoint import LoRAEMA


class AdapterTests(unittest.TestCase):
    @torch.no_grad()
    def test_scaling_and_eval(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.safetensors"
            a, b = torch.tensor([[2., 3.]]), torch.tensor([[1.], [-1.]])
            save_file({"a": a, "b": b, "alpha": torch.tensor(.25)}, path)
            with safe_open(path, framework="pt", device="cpu") as source:
                for alpha, scale in ((None, .5), ("alpha", .125)):
                    layer = runtime.LoRA(nn.Linear(2, 2, bias=False).requires_grad_(False), 0, 0.)
                    layer.base.weight.zero_()
                    layer.attach(adapters.Pair("toy", 2, 2, "a", "b", alpha), source, .5)
                    x = torch.tensor([[1., 2.]])
                    torch.testing.assert_close(layer(x), (x @ a.T @ b.T) * scale)
                    torch.testing.assert_close(layer.eval()(x), torch.zeros_like(x))
                    self.assertEqual(set(layer.state_dict()), {"base.weight"})

    def test_frozen_coverage(self):
        for variant in (1, 2, 3):
            with self.subTest(variant=variant):
                self.check_layout(variant)

    def check_layout(self, variant):
        with torch.device("meta"):
            model = runtime.Ideogram46().requires_grad_(False).bfloat16()
            model.layers[0].attention.o = runtime.LoRA(model.layers[0].attention.o, 2, 2.)
        tensors = {}
        rank = adapters.RANKS[variant]
        for pair in adapters.LAYOUTS[variant]:
            tensors[pair.down] = torch.empty(rank, pair.inputs, device="meta", dtype=torch.bfloat16)
            tensors[pair.up] = torch.empty(pair.outputs, rank, device="meta", dtype=torch.bfloat16)
            if pair.alpha:
                tensors[pair.alpha] = torch.tensor(float(rank))
        def metadata(key):
            return SimpleNamespace(get_shape=lambda: list(tensors[key].shape),
                                   get_dtype=lambda: "F32" if key.endswith(".alpha") else "BF16")
        with patch.object(runtime, "safe_open") as opened:
            source = opened.return_value.__enter__.return_value
            source.keys.side_effect = tensors.keys
            source.get_slice.side_effect = metadata
            source.get_tensor.side_effect = tensors.__getitem__
            runtime.attach_adapter(model, "synthetic", .75)
        attached = [m for m in model.modules() if isinstance(m, runtime.LoRA)]
        self.assertEqual(len(attached), 204 if variant == 3 else 170)
        self.assertTrue(all(m.aux_scale == .75 and m.aux_a.shape[0] == rank for m in attached))
        for block in model.layers:
            self.assertEqual(isinstance(block.adaln_modulation, runtime.LoRA), variant == 3)
        self.assertIsInstance(model.final_layer.adaln_modulation, nn.Linear)
        self.assertFalse(any("aux_" in key for key in model.state_dict()))
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 2 * (4608 + 4608))
        self.assertEqual(len(list(runtime.projections(model))), 170)
        chosen = model.layers[0].attention.o
        chosen.down = nn.Parameter(torch.ones_like(chosen.down, device="cpu"))
        chosen.up = nn.Parameter(torch.ones_like(chosen.up, device="cpu"))
        ema = LoRAEMA(model, .999)
        self.assertEqual(set(ema.params), {"layers.0.attention.o.down", "layers.0.attention.o.up"})
        for shadow in (None, ema.shadow):
            export = runtime.export_weights(model, SimpleNamespace(world=1), shadow=shadow)
            self.assertEqual(set(export), {"lora_unet_layers_0_attention_o" + suffix
                                           for suffix in (".alpha", ".lora_down.weight", ".lora_up.weight")})
