from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json

from PIL import Image
from safetensors import safe_open
import torch

from krea2 import project as pr, cache, model, worker
from krea2.web import KreaTrainer, cache_key
from krea2.export import publish
from ideogram46_trainer.gui import project as shared


class KreaTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(pr, "ROOT", self.root))
        self.enterContext(patch.object(shared, "ROOT", self.root))
        self.c = dict(pr.defaults(), data="dataset/example", steps=3)
        self.report = SimpleNamespace(key="fixture", items=[dict(source_size=list(shape)) for shape in
                                      [(32, 32), (48, 32), (32, 32), (32, 32), (48, 32)]])

    def test_architecture_and_layout(self):
        with torch.device("meta"):
            net = model.Krea2()
            self.assertEqual(len(net.state_dict()), 430)
            self.assertEqual(sum(p.numel() for p in net.parameters()), pr.PARAMETERS)
            for devices in (1, 2, 8, 28):
                sizes = [0]*devices
                for key, p in net.named_parameters():
                    index = pr.block_device(int(key.split(".")[1]), devices) if key.startswith("blocks.") else (
                        devices-1 if key.startswith("last.") else 0)
                    sizes[index] += p.numel()
                self.assertEqual(pr.full_memory(dict(self.c, gpus=devices)), [n*16 for n in sizes])
            for key, shape in pr.SPECS[0].tensors:
                self.assertEqual(tuple(net.state_dict()[key].shape), shape)
            net.recompute = net.full = False
            net.devices = [torch.device("meta")]*28
            result = net(torch.empty(2, 16, 4, 6), torch.empty(2), torch.empty(2, 7, 12, 2560),
                         torch.empty(2, 7, dtype=torch.bool))
            self.assertEqual(result.shape, (2, 6, 64))
            net.requires_grad_(False)
            for block in net.blocks:
                for name in pr.PROJECTIONS:
                    block.get_submodule(name).adapt(self.c["rank"], self.c["alpha"], "meta")
            self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad), pr.count(self.c))
        z = torch.arange(16).reshape(1, 1, 4, 4)
        self.assertEqual(model.patches(z)[0, 0].tolist(), [0, 1, 4, 5])
        q = torch.randn(1, 2, 7, 128)
        result = model.rotate(q, model.rotary(3, 2, 2, "cpu"))
        torch.testing.assert_close(result[:, :, :3], q[:, :, :3])
        torch.testing.assert_close(result.norm(dim=-1), q.norm(dim=-1))

    def test_optimizer_state_layout(self):
        with torch.device("meta"):
            net = model.Krea2()
        for name in ("adamw_adv", "adafactor"):
            c = pr.config(dict(self.c, optimizer=name, gpus=8, full=True))
            sizes = [0]*8
            for key, p in net.named_parameters():
                gpu = 7 if key.startswith("last.") else 0
                if key.startswith("blocks."):
                    gpu = pr.block_device(int(key.split(".")[1]), 8)
                sizes[gpu] += 4*(p.numel() if name == "adamw_adv" else sum(p.shape))
            self.assertEqual(sizes, pr.full_memory(c, state_only=True))
            self.assertEqual(sum(sizes), pr.optimizer_bytes(c))
            c.update(full=False, stream=True, ram_blocks=8)
            before = pr.plan(c, self.report)[1]
            self.assertEqual(before == pr.plan(dict(c, beta1=.75), self.report)[1], name == "adafactor")
            self.assertNotEqual(before, pr.plan(dict(c, optimizer="adamw"), self.report)[1])
            self.assertEqual(pr.optimizer_bytes(c), 4*pr.count(c) if name == "adamw_adv" else
                             4*28*sum(m+2*c["rank"] for m in pr.PROJECTIONS.values()))

    def test_partial_offload_layout(self):
        with torch.device("meta"):
            net = model.Krea2()
        for gpus in (1, 2, 8, 28):
            for n in (0, 1, 8, 27, 28):
                c = pr.config(dict(self.c, gpus=gpus, stream=bool(n), ram_blocks=n or 28, ema=True, ema_cpu=False))
                offloaded, sizes = pr.lora_layout(c)
                self.assertEqual(len(offloaded), n)
                expected = [0]*gpus
                ram = 0
                for key, p in net.named_parameters():
                    gpu = gpus-1 if key.startswith("last.") else 0
                    if key.startswith("blocks."):
                        i = int(key.split(".")[1])
                        if i in offloaded and p.ndim == 2:
                            ram += 2*p.numel()
                            continue
                        gpu = pr.block_device(i, gpus)
                    expected[gpu] += p.numel() * (4 if p.ndim == 1 else 2)
                for i in c["blocks"]:
                    expected[pr.block_device(i, gpus)] += 20 * pr.count(c) // 28
                self.assertEqual(expected, sizes)
                self.assertEqual(ram, n*2*pr.BLOCK_MATRICES)
                info = KreaTrainer().summary(c, False)
                self.assertEqual(info["ram_weights"], round(ram/2**30, 2))
                self.assertEqual(info["gpu_base"], [round(b/2**30, 2) for b in expected])
                self.assertEqual(info["parameters"], pr.count(self.c))
        for bad in (0, 29, -1, 3.1, True):
            with self.assertRaises(ValueError):
                pr.config(dict(self.c, ram_blocks=bad))

    def test_offload_resume_and_profiles(self):
        old = dict(self.c)
        old.pop("ram_blocks")
        self.assertEqual(pr.config(old), self.c)
        for k in pr.DW_DEFAULTS:
            old.pop(k)
        self.assertEqual(pr.config(old), self.c)
        partial = pr.config(dict(self.c, ram_blocks=8))
        path = self.root / "partial.toml"
        pr.save(path, partial)
        self.assertEqual(pr.read(path), partial)
        self.assertEqual(cache_key(self.c, self.report), cache_key(partial, self.report))
        signature = pr.plan(self.c, self.report)[1]
        self.assertEqual(pr.plan(partial, self.report)[1], signature)
        self.assertEqual(pr.plan(dict(partial, stream=False), self.report)[1], signature)

    def test_disk_batch_reads(self):
        from safetensors.torch import load_file
        a, b, empty, image = [self.root / (name + ".safetensors") for name in ("a", "b", "empty", "image")]
        x = torch.arange(12, dtype=torch.bfloat16).reshape(3, 2, 2)
        z = torch.ones((16, 4, 4), dtype=torch.bfloat16)
        for path, data in ((a, x), (b, x[:1]), (empty, x[:1]*0), (image, z)):
            cache.store(path, data)
        entries = ([(a, image), (b, image)], empty)
        with patch("torch.stack", side_effect=AssertionError), patch("torch.nn.utils.rnn.pad_sequence", side_effect=AssertionError):
            text, latent, mask, positions = worker.read_batch(self.c, [(9, 0)], entries)
        self.assertTrue(torch.equal(text, x[None]) and torch.equal(latent, z[None]))
        self.assertIsNone(mask)
        self.assertEqual(positions, [9])
        batch = [(9, 0), (10, 1), (11, 0)]
        with patch("safetensors.torch.load_file", wraps=load_file) as load:
            text, latent, mask, positions = worker.read_batch(self.c, batch, entries)
            self.assertEqual(load.call_count, 3)
        self.assertTrue(torch.equal(text, torch.nn.utils.rnn.pad_sequence([x, x[:1], x], batch_first=True)))
        self.assertTrue(torch.equal(latent, torch.stack([z, z, z])))
        self.assertEqual(mask.tolist(), [[True]*3, [True, False, False], [True]*3])
        self.assertEqual(positions, [9, 10, 11])
        text, _, mask, _ = worker.read_batch(dict(self.c, caption_dropout=1.), batch, entries)
        self.assertTrue(torch.equal(text, torch.zeros_like(text)))
        self.assertIsNone(mask)

    def test_modes_buckets_and_gpu_split(self):
        c = pr.config(dict(self.c, batch_size=2, accumulate=2, gpus=8, full=True, ema=True))
        self.assertFalse(c["stream"] or c["ema"])
        run, sig = pr.plan(c, self.report)
        self.assertEqual((run.batch, run.steps, run.total), (4, 6, 15))
        self.assertEqual(pr.count(c), pr.PARAMETERS)
        self.assertEqual({pr.block_device(i, 8) for i in range(28)}, set(range(8)))
        self.assertNotEqual(sig, pr.plan(dict(c, full=False), self.report)[1])
        groups = list(worker.batches(c, self.report.items, {}, 0, 10))
        self.assertEqual([p for group in groups for p, _ in group], list(range(10)))
        for group in groups:
            self.assertLessEqual(len(group), 2)
            self.assertEqual(len({tuple(self.report.items[i]["source_size"]) for _, i in group}), 1)
        for kw in (dict(gpus=0), dict(gpus=29), dict(recompute=False, stream=True), dict(rank=0),
                   dict(blocks=[28]), dict(lr=0.), dict(projections=["fake"]), dict(data="../outside")):
            with self.assertRaises(ValueError):
                pr.config(dict(c, full=False, **kw))

    def test_dw_sampling_and_legacy_signature(self):
        old = {k: v for k, v in self.c.items() if k not in pr.DW_DEFAULTS}
        self.assertEqual(pr.config(old), self.c)
        def signature(c):
            return pr.plan(c, self.report)[1]
        bell = dict(self.c, timestep_sampling="dw_exp", dw_shape="bell", dw_center=.62, dw_end=2.)
        self.assertNotEqual(signature(bell), signature(dict(bell, dw_end=1.)))
        self.assertEqual(signature(bell), signature(dict(bell, dw_uniform=7., dw_peak=.25)))
        path = self.root / "bell.toml"
        pr.save(path, bell)
        self.assertEqual(pr.read(path), bell)
        peak = dict(bell, dw_shape="peak")
        for k in pr.BELL_DEFAULTS:
            peak.pop(k)
        self.assertEqual(signature(pr.config(peak)), signature(peak))
        self.assertEqual(signature(old), signature(dict(self.c, dw_left=9.)))
        for full in (True, False):
            c = pr.config(dict(self.c, full=full, timestep_sampling="dw_exp", dw_shape="falling", dw_right=8.))
            self.assertEqual(cache_key(c, self.report), cache_key(self.c, self.report))
            self.assertEqual(signature(c), signature(dict(c, dw_peak=1., dw_left=3., logit_mean=2.)))
            self.assertNotEqual(signature(c), signature(dict(c, dw_right=4.)))
            self.assertNotEqual(signature(c), signature(dict(c, dw_uniform=50.)))
            trainer = KreaTrainer()
            trainer.reviewed, trainer.report = pr.source(c), self.report
            self.report.groups = {((32, 32),): [0]}
            bins = trainer.summary(c, False)["noise_bins"]
            self.assertGreater(bins[0], bins[-1])
            self.assertAlmostEqual(sum(bins), 100)

    def test_resume_profiles_and_cache(self):
        c = self.c
        old = {k:c[k] for k in ("model_id", "name", "models", *(s.key for s in pr.SPECS))}
        self.assertEqual(pr.config(old), pr.defaults())
        run, sig = pr.plan(c, self.report)
        cp = pr.local("runs/krea2/sample/checkpoints/step-00000005")
        cp.mkdir(parents=True)
        (cp / "rank-00.pt").touch()
        (cp / "complete.json").write_text(json.dumps(dict(signature=sig, position=5, step=5)))
        resumed = pr.config(dict(c, resume=pr.rel(cp)))
        nxt, _ = pr.plan(resumed, self.report)
        self.assertEqual((nxt.start, nxt.steps, nxt.offset, list(nxt.lora_saves)), (5, run.steps, 5, [2, 3]))
        for key in ("lr", "shift"):
            with self.assertRaises(ValueError):
                pr.plan(dict(resumed, **{key: .9}), self.report)
        self.assertEqual(cache_key(c, self.report), cache_key(dict(c, lr=.1), self.report))
        self.assertNotEqual(cache_key(c, self.report), cache_key(dict(c, caption_dropout=.1), self.report))

    def test_synthetic_export_contract(self):
        c = dict(self.c, blocks=[0], projections=["attn.wq"], rank=2, alpha=2.)
        prefix = "blocks.0.attn.wq"
        params = {prefix + ".down": torch.zeros(2, 8), prefix + ".up": torch.ones(8, 2)}
        out = pr.output(c)
        self.assertEqual(out.folder, self.root / "output/krea2/example/lora")
        publish(out.file(1), params, c, 5)
        publish(out.averaged().file(1), params, c, 5, ema=True)
        with safe_open(str(out.file(1)), framework="pt") as f:
            self.assertEqual(f.get_tensor("diffusion_model." + prefix + ".alpha").item(), 2.)
            self.assertEqual(f.get_tensor("diffusion_model." + prefix + ".lora_up.weight").dtype, torch.bfloat16)
        with self.assertRaises(FileExistsError):
            publish(out.file(1), params, c, 5)
        full = dict(c, full=True)
        path = pr.output(full).file(1)
        self.assertEqual(path, out.folder.parent / "finetuning/example_epoch_0000000001.safetensors")
        self.assertIsNone(pr.output(full).conflict([1]))
        publish(path, {"first.weight": torch.zeros(2, 8)}, full, 5)
        self.assertEqual(pr.output(full).conflict([1]), path)
        trainer = KreaTrainer()
        self.assertEqual(trainer.api("files", dict(cfg=c)), [out.file(1).name, "ema/" + out.averaged().file(1).name])
        self.assertEqual(trainer.api("files", dict(cfg=full)), [path.name])
        with safe_open(str(path), framework="pt") as f:
            self.assertEqual(f.keys(), ["first.weight"])

    def test_controller_uses_separate_process_and_review(self):
        c = self.c
        folder = pr.local(c["data"])
        folder.mkdir(parents=True)
        Image.new("RGB", (32, 48)).save(folder / "a.png")
        (folder / "a.txt").write_text("sample")
        for spec in pr.SPECS:
            path = pr.weight(c, spec.key)
            path.parent.mkdir(exist_ok=True, parents=True)
            path.touch()
        trainer = KreaTrainer()
        with patch.object(pr, "validate_models"), patch.object(trainer, "process") as process:
            trainer.execute("review", c, {})
            info = trainer.summary(c, False)
            self.assertEqual((info["steps"], info["buckets"], info["tokens"]), (3, 1, 6))
            self.assertFalse(cache.ready(c, trainer.report))
            with patch("krea2.web.ready", side_effect=[False, True, True]), patch.object(pr, "check_space"):
                trainer.execute("cache", c, {})
                trainer.execute("train", c, {})
            calls = [call.args[0] for call in process.call_args_list]
            self.assertEqual([cmd[4] for cmd in calls], ["cache", "train"])
            for cmd in calls:
                self.assertEqual(cmd[3], "krea2.worker")
                self.assertFalse(Path(cmd[5]).is_absolute())
                self.assertEqual(pr.read(pr.local(cmd[5])), c)
            (folder / "a.txt").write_text("changed")
            with self.assertRaises(ValueError):
                trainer.execute("train", c, {})
            self.assertIsNone(trainer.cache_key)
