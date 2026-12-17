import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file

from minimax_h3 import project as pr
from minimax_h3 import inventory as inv
from minimax_h3.convrot import ConvRot, rotation
from minimax_h3.ref2va import CurveTime, FrozenResidual, assemble, unpack
from minimax_h3.export import publish


class Shapes:
    def __init__(self):
        self.data = {}

    def put(self, key, shape, dtype=torch.bfloat16):
        self.data[key] = torch.empty(shape, device="meta", dtype=dtype)

    def get_tensor(self, key):
        return self.data[key]

    def get_slice(self, key):
        return SimpleNamespace(get_dtype=lambda: "I8" if self.data[key].dtype == torch.int8 else "BF16")


def fake_base():
    base, adapter = Shapes(), Shapes()
    base.put("adaln_t_table", (1025, 8))
    base.put("rope.inv_freq", (16,))
    for name, rows, cols in [("condition_proj", 5376, 5120), ("video_patch_proj", 5376, 96),
                             ("audio_patch_proj", 5376, 32), ("final_layer.adaln_proj.linear", 10752, 8),
                             ("final_layer.audio_out", 32, 5376), ("final_layer.video_out", 96, 5376)]:
        base.put(name + ".weight", (rows, cols))
        base.put(name + ".bias", (rows,))
    for name in ("final_layer.norm", "token_refiner.final_norm"):
        base.put(name + ".weight", (5376,))
    for i in range(50):
        base.put(f"blocks.{i}.adaln_proj.linear.weight", (96768, 8))
        base.put(f"blocks.{i}.adaln_proj.linear.bias", (96768,))
    for stem, (rows, cols) in inv.projections():
        block = stem.rsplit(".", 2)[0]
        for suffix, width in [("norm1", 5376), ("norm2", 5376), ("attn.q_norm", 128), ("attn.k_norm", 128)]:
            base.put(f"{block}.{suffix}.weight", (width,))
        quant = stem.startswith("blocks.")
        base.put(stem + ".weight", (rows, cols), torch.int8 if quant else torch.bfloat16)
        if quant:
            base.put(stem + ".weight_scale", (rows, 1), torch.float32)
        adapter.put(f"diffusion_model.{stem}.lora_A.weight", (32, cols))
        adapter.put(f"diffusion_model.{stem}.lora_B.weight", (rows, 32))
    return base, adapter


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.c = dict(pr.defaults(), mode="ref2va")

    def test_all_native_layers_meta_only(self):
        base, adapter = fake_base()
        if not (pr.ASSETS / "transformer_ref/config.json").is_file():
            self.enterContext(patch("minimax_h3.ref2va.MiniMaxH3Transformer3DModel.load_config", return_value={}))
        net = assemble(self.c, base, adapter, lambda i: "meta")
        self.assertEqual(sum(isinstance(m, ConvRot) for m in net.modules()), 300)
        self.assertEqual(sum(isinstance(m, FrozenResidual) for m in net.modules()), 312)
        self.assertEqual(net.transformer_blocks[0].adaln_proj.linear.weight.dtype, torch.float32)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))

    def test_rotation_and_frozen_residual(self):
        h = rotation(torch.device("cpu"), torch.float32)
        torch.testing.assert_close(h @ h.T, torch.eye(256))
        self.assertEqual(h[0, 3].item(), -1/16)
        weight = torch.randint(-100, 100, (6, 512), dtype=torch.int8)
        scale = torch.arange(1, 7).view(6, 1).float() / 64
        w = (weight.float().view(-1, 256) @ h.T).reshape(6, 512) * scale
        x = torch.randn(3, 512)
        down, up = torch.randn(2, 512), torch.randn(6, 2)
        for stream in (True, False):
            mod = ConvRot(weight, scale, "cpu", stream)
            fixed = FrozenResidual(down, up, -0.5)
            mod.register_forward_hook(fixed.add)
            self.assertFalse(list(fixed.parameters()))
            expected = x @ w.T - 0.5 * (x @ down.T @ up.T)
            torch.testing.assert_close(mod(x), expected, atol=0.0002, rtol=1e-5)

    def test_projection_order_and_time_curve(self):
        a = torch.arange(12).view(6, 2)
        torch.testing.assert_close(unpack(a, "blocks.0.mlp.fc1.weight", None), a.roll(3, 0))
        torch.testing.assert_close(unpack(a, "qkv", 1), a[2:4])
        curve = CurveTime(torch.tensor([[0.], [10.], [30.]]))
        torch.testing.assert_close(curve(torch.tensor([0., .25, .75, 1.])).flatten(), torch.tensor([0., 5., 20., 30.]))

    @unittest.skipUnless((pr.ASSETS / "processor/tokenizer.json").is_file(), "Optional MiniMax H3 tokenizer")
    def test_packed_references_with_simulated_qwen(self):
        import numpy as np
        from PIL import Image
        from minimax_h3 import prepare as p
        from minimax_h3.conditioning import Layer50

        class Stub:
            config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=64))

            def __call__(self, input_ids, **kwargs):
                return SimpleNamespace(last_hidden_state=torch.zeros((*input_ids.shape, 5120)))

        root = pr.ASSETS / "processor"
        processor = p.Qwen3VLProcessor.from_pretrained(root, local_files_only=True)
        tok = p.Qwen2TokenizerFast.from_pretrained(root, local_files_only=True)
        self.assertEqual(tok.encode("<d>"), [151669])
        processor.tokenizer = tok
        components = SimpleNamespace(text_encoder=Layer50(Stub()), tokenizer=tok, processor=processor,
                                     _execution_device=torch.device("cpu"), text_encoder_layer=50,
                                     text_tag=1, video_tag=0, fps=24)
        references = [p.refs.MiniMaxH3ImageReference(Image.new("RGB", (256, 256))),
                      p.refs.MiniMaxH3VideoReference(frames=np.zeros((56, 256, 256, 3), dtype=np.uint8), fps=24),
                      p.refs.MiniMaxH3AudioReference(audio=torch.zeros(2, 64000), sample_rate=32000)]
        state = p.PipelineState(values=dict(prompt="Test", normalized_references=references))
        _, state = p.enc.MiniMaxH3Ref2VATextEncoderStep()(components, state)
        tags = state.get("text_token_tags")
        self.assertEqual(state.get("prompt_embeds").shape, (1, len(tags), 5120))
        video = [torch.zeros(1, 24, n, 16, 16) for n in (1, 17)]
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import video_latent_num_frames
        for frames, video_rows, audio_rows in [(73, 1408, 244), (90, 1728, 300), (124, 2368, 414)]:
            with self.subTest(frames=frames):
                packed = p.layout.MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
                    tags, references, video, [torch.zeros(160, 32)], video_latent_num_frames(frames, 17, 5),
                    16, 16, p.audio_latent_num_frames(frames), p.PATCH, 2, 2, 0)
                pos, _, vi, ai, ti, nv, na = packed
                self.assertEqual((nv, na, len(vi) - nv, len(ai) - na), (1152, 160, video_rows, audio_rows))
                self.assertEqual(len(pos), len(vi) + len(ai) + len(ti))

    def test_profiles_and_resume(self):
        legacy = {k: v for k, v in self.c.items() if k not in ("ref_format", "adapter_strength")}
        self.assertFalse(pr.native(pr.config(legacy)))
        self.assertEqual(pr.plan(legacy, 1, "x")[1], pr.plan(pr.config(legacy), 1, "x")[1])
        self.assertNotEqual(pr.plan(self.c, 1, "x")[1], pr.plan(dict(self.c, adapter_strength=0.), 1, "x")[1])
        with self.assertRaisesRegex(ValueError, "INT8"):
            pr.plan(self.c, 1, "x", full=True)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.toml"
            pr.save(path, dict(self.c, adapter_strength=-0.5))
            self.assertEqual(pr.read(path)["adapter_strength"], -0.5)

    def test_missing_optional_configs(self):
        with tempfile.TemporaryDirectory() as td, patch.object(pr, "ASSETS", Path(td)):
            with self.assertRaisesRegex(ValueError, "INSTRUCTIONS.md"):
                pr.inventory(dict(pr.defaults(), mode="ref2va", ref_format="convrot"), strict=True)

    def test_inventory_rejects_wrong_layout(self):
        fmt = dict(format="int8_tensorwise", convrot=True, convrot_groupsize=256)
        inv.check_format(json.dumps(fmt))
        with self.assertRaises(ValueError):
            inv.check_format(json.dumps(dict(fmt, convrot=False)))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v3.safetensors"
            save_file({"v": torch.ones(1)}, path)
            with self.assertRaisesRegex(ValueError, "Ref2VA"):
                inv.validate("adapter_v3", path)

    def test_only_character_lora_is_published(self):
        c = dict(self.c, blocks=[0], projections=["out"], rank=2, alpha=2.)
        layers = SimpleNamespace(down=nn.Linear(4, 2, bias=False), up=nn.Linear(2, 3, bias=False))
        engine = SimpleNamespace(c=c, adapters={"b0_out_0": layers}, full=False)
        with tempfile.TemporaryDirectory(dir=pr.ROOT) as td:
            path = Path(td) / "test.safetensors"
            publish(engine, path, 1)
            with safe_open(path, framework="pt") as f:
                self.assertEqual(len(f.keys()), 3)
                self.assertEqual(f.metadata()["adapter_included"], "false")
                torch.testing.assert_close(f.get_tensor("blocks.0.attn.out_proj.lora_up.weight"),
                                           layers.up.weight.bfloat16())
