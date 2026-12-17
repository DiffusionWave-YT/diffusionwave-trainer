import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from ideogram46_trainer import checkpoint, cli, data, runtime, web
from ideogram46_trainer.gui import project as pr
from ideogram46_trainer.optimization import DWExponential, DW_SHAPES, noise_distribution, recipe_signature, shifted_sigma, build_optimizer


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        for key, name in dict(ROOT="", RUNS="runs", OUTPUT="output", PROFILES="profiles").items():
            self.enterContext(patch.object(pr, key, self.root / name))
        self.cfg = pr.official_lora(dict(pr.defaults(), include=["sample"]))

    def test_preset_profile_and_command(self):
        old = dict(pr.defaults(), include=["sample"], resume="runs/old", adapter=2)
        c = web.Trainer().api("official", {"cfg": old})
        self.assertEqual(c, self.cfg)
        self.assertEqual((c["resume"], c["adapter"], old["adapter"]), ("", 0, 2))
        for accumulation in (48, 1):
            c["accumulate"] = accumulation
            path = pr.PROFILES / "test.toml"
            pr.save(path, c)
            self.assertEqual(pr.read(path), c)
            run = pr.validate_settings(c, 70)
            self.assertEqual((run.steps, run.batch, run.total), (2500, accumulation, 2500 * accumulation))
            self.assertEqual(list(run.lora_saves), [500, 1000, 1500, 2000, 2500])
            self.assertEqual(run.checkpoints, 5)
            with patch.object(pr, "index_path", return_value=self.root / "cache/index.json"):
                self.assertIn("--empty-text", pr.prepare_command(c, [{}]))
                cmd = pr.train_command(c, [{}], "test", self.root / "control")
            a = cli.parser().parse_args(cmd[4:])
            self.assertEqual((a.rank, a.alpha, a.batch_size, a.accumulate), (256, 256., 1, accumulation))
            self.assertEqual((a.lr, a.beta2, a.eps, a.decay, a.warmup, a.seed), (1e-5, .95, 1e-15, 0., 0, 0))
            self.assertEqual((a.logit_mean, a.logit_std, a.caption_dropout, a.ema_decay), (1., 1., .1, .999))
            self.assertTrue(a.ema and a.ema_cpu and a.recompute)
            self.assertEqual(recipe_signature(vars(a)), pr.recipe(c))
            self.assertEqual(web.summary(c, [{}])["saves"], 5)

    def test_exponential_lr_profile_preview_and_command(self):
        old = self.cfg.copy()
        old.pop("lr_final")
        self.assertEqual(web.config(old), self.cfg)
        c = dict(self.cfg, lr_curve="exponential", lr=1e-4, lr_final=1e-6, steps=7, warmup=3)
        path = pr.PROFILES / "curve.toml"
        pr.save(path, c)
        self.assertEqual(pr.read(path), c)
        self.assertEqual(web.cache_selection(c), web.cache_selection(old))
        preview = web.summary(c, [{}])["curve"]
        self.assertEqual((preview[2], preview[-1]), (1e-4, 1e-6))
        self.assertAlmostEqual(preview[4], 1e-5, places=14)
        with patch.object(pr, "index_path", return_value=self.root / "cache/index.json"):
            cmd = pr.train_command(c, [{}], "test", self.root / "control")
        self.assertNotIn("--lr-end-percent", cmd)
        a = cli.parser().parse_args(cmd[4:])
        self.assertEqual((a.lr_curve, a.lr, a.lr_final, a.warmup), ("exponential", 1e-4, 1e-6, 3))
        for k in ("lr", "lr_final"):
            with self.assertRaises(ValueError):
                web.config(dict(c, **{k: 0.}))

    def test_legacy_and_validation(self):
        old = {k: v for k, v in pr.defaults().items() if k not in pr.LORA_DEFAULTS}
        self.assertEqual(pr.recipe(web.config(old)), {})
        self.assertEqual(pr.recipe(pr.profile_from_values(old)), {})
        for field, invalid in [("logit_std", 0.), ("logit_mean", float("nan")), ("caption_dropout", -.1),
                               ("caption_dropout", 1.1), ("ema_decay", 1.), ("timestep_sampling", "invalid")]:
            with self.assertRaises(ValueError):
                web.config(dict(self.cfg, **{field: invalid}))
        self.assertEqual(web.config(dict(self.cfg, logit_mean=-1.))["logit_mean"], -1.)
        self.assertNotEqual(web.cache_selection(self.cfg), web.cache_selection(dict(self.cfg, caption_dropout=0.)))
        self.assertEqual(pr.recipe(self.cfg), pr.recipe(dict(self.cfg, ema_cpu=False)))
        self.assertAlmostEqual(pr.resident(dict(self.cfg, ema_cpu=False)) - pr.resident(self.cfg),
                               4 * pr.parameters(self.cfg) / 2**30)

    def test_dw_profiles_cli_and_limits(self):
        old = {k: v for k, v in self.cfg.items() if k not in pr.DW_DEFAULTS}
        self.assertEqual(web.config(old), self.cfg)
        self.assertEqual(pr.recipe(old), pr.recipe(self.cfg))
        for shape in DW_SHAPES:
            c = dict(self.cfg, timestep_sampling="dw_exp", dw_shape=shape, dw_peak=.37,
                     dw_left=7., dw_right=3., dw_uniform=12.)
            self.assertEqual(web.cache_selection(c), web.cache_selection(old))
            path = pr.PROFILES / "dw.toml"
            pr.save(path, c)
            self.assertEqual(pr.read(path), c)
            with patch.object(pr, "index_path", return_value=self.root / "cache/index.json"):
                cmd = pr.train_command(c, [{}], "test", self.root / "control")
            args = cli.parser().parse_args(cmd[4:])
            self.assertEqual(recipe_signature(vars(args)), pr.recipe(c))
            self.assertEqual("--dw-peak" in cmd, shape == "peak")
            self.assertEqual("--dw-left" in cmd, shape != "falling")
            self.assertEqual("--dw-right" in cmd, shape != "rising")
        full = cli.parser().parse_args(["full", "--index", "index", "--run", "run", "--steps", "5",
                                       "--timestep-sampling", "dw_exp", "--dw-shape", "rising", "--dw-left", "0"])
        self.assertEqual(recipe_signature(vars(full)), dict(timestep_sampling="dw_exp", dw_shape="rising",
                                                            dw_left=0., dw_uniform=20.))
        for k, v in (("dw_peak", 1.2), ("dw_shape", "invalid"), ("dw_left", -1), ("dw_right", 41),
                     ("dw_uniform", 101), ("dw_left", float("nan")), ("dw_peak", float("inf"))):
            with self.assertRaises(ValueError):
                web.config(dict(c, **{k: v}))

    def test_dw_bell_profile_and_legacy(self):
        c = dict(self.cfg, timestep_sampling="dw_exp", dw_shape="bell", dw_start=2., dw_end=.5,
                 dw_height=8., dw_center=.35, dw_left=3., dw_right=7.)
        with patch.object(pr, "index_path", return_value=self.root / "cache/index.json"):
            cmd = pr.train_command(c, [{}], "test", self.root / "control")
        args = cli.parser().parse_args(cmd[4:])
        self.assertEqual(recipe_signature(vars(args)), pr.recipe(c))
        self.assertNotIn("--dw-uniform", cmd)
        self.assertEqual(pr.recipe(c), pr.recipe(dict(c, dw_peak=.2, dw_uniform=40.)))
        for k, v in (("dw_start", -1.), ("dw_end", 9.), ("dw_height", 0.), ("dw_height", 101.),
                     ("dw_center", 0.), ("dw_center", 1.), ("dw_height", float("nan"))):
            with self.assertRaises(ValueError):
                web.config(dict(c, **{k: v}))
        old = dict(c, dw_shape="peak")
        for key in ("dw_start", "dw_height", "dw_end", "dw_center"):
            old.pop(key)
        self.assertEqual(pr.recipe(web.config(old)), pr.recipe(old))
        self.assertEqual(pr.recipe(old), pr.recipe(dict(c, dw_shape="peak")))

    def test_dw_bell_peak_and_tails(self):
        c = dict(self.cfg, timestep_sampling="dw_exp", dw_shape="bell", shift=1., dw_start=1., dw_height=10., dw_end=2.)
        def bins(**kw):
            v = dict(c, **kw)
            return noise_distribution(v, pr.shift_schedule(v), 1500)
        self.assertEqual(bins(dw_start=10., dw_end=10.), [2.5]*40)
        self.assertGreater(bins()[-1], bins()[0])
        self.assertGreater(bins(dw_left=20., dw_right=20.)[19], bins()[19])
        self.assertEqual(bins(), bins(dw_start=2., dw_height=20., dw_end=4.))
        b = bins(dw_center=.7, dw_start=0., dw_end=0.)
        self.assertIn(b.index(max(b)), (27, 28))
        for k in (0., 1e-10, 1e-5, 5., 40.):
            v = dict(c, dw_center=.35, dw_left=k, dw_right=40., dw_start=0.)
            dist = DWExponential.from_config(v)
            for u in (0., .001, .1, .5, .999, 1.):
                self.assertAlmostEqual(dist.cdf(dist.sample(u)), u, places=8)
            self.assertAlmostEqual(sum(noise_distribution(v, pr.shift_schedule(v), 50)), 100.)

    def test_dw_distribution_matches_samples_after_shift(self):
        for shape in DW_SHAPES:
            c = dict(self.cfg, timestep_sampling="dw_exp", dw_shape=shape, dw_peak=.35, dw_uniform=15.,
                     dw_left=9., dw_right=3., shift=1.7)
            dist = DWExponential.from_config(c)
            bins = noise_distribution(c, pr.shift_schedule(c), 100)
            self.assertAlmostEqual(sum(bins), 100)
            observed = [0] * len(bins)
            for i in range(10000):
                sigma = shifted_sigma(dist.sample((i + .5) / 10000), 1.7)
                observed[int(sigma * len(bins))] += 1
            for expected, count in zip(bins, observed):
                self.assertAlmostEqual(expected, count / 100, delta=.021)
            c.update(shift_curve="linear", shift_final=.3)
            preview = web.summary(c, [{}])["noise_bins"]
            self.assertAlmostEqual(sum(preview), 100)
            self.assertGreater(sum(preview[:20]), sum(bins[:20]))

    def test_dw_limits_and_repeatability(self):
        c = dict(self.cfg, timestep_sampling="dw_exp", dw_left=40., dw_right=40., dw_uniform=0.)
        def bins(**kw):
            cfg = dict(c, shift=1., **kw)
            return noise_distribution(cfg, pr.shift_schedule(cfg), 50)
        self.assertEqual(bins(dw_uniform=100.), [2.5]*40)
        self.assertEqual(bins(dw_left=0., dw_right=0.), [2.5]*40)
        self.assertEqual(bins(dw_peak=0.), bins(dw_shape="falling"))
        self.assertEqual(bins(dw_peak=1.), bins(dw_shape="rising"))
        self.assertGreater(bins(dw_shape="rising")[-1], 60.)
        self.assertGreater(bins(dw_shape="falling")[0], 60.)
        self.assertGreater(sum(bins(dw_left=1.)[:20]), 90.)
        target = torch.empty((12, 3))
        noise, levels = cli.sample_noise(target, range(12), 42, 1., "dw_exp", config=c)
        again, shifted = cli.sample_noise(target[3:], range(3, 12), 42, 2., "dw_exp", config=c)
        self.assertTrue(torch.equal(noise[3:], again))
        self.assertTrue(torch.equal(shifted_sigma(levels[3:], 2.), shifted))
        self.assertTrue(((levels > 0) & (levels < 1)).all())

    def test_sampling_and_preview(self):
        tensor = torch.empty((8, 2))
        noise, sigma = cli.sample_noise(tensor, range(8), 42, 1., "logit_normal")
        noise2, sigma2 = cli.sample_noise(tensor[3:], range(3, 8), 42, 1., "logit_normal")
        self.assertTrue(torch.equal(noise[3:], noise2) and torch.equal(sigma[3:], sigma2))
        _, shifted = cli.sample_noise(tensor, range(8), 42, 2., "logit_normal")
        self.assertTrue(torch.all(shifted > sigma))
        for mode in ("uniform", "logit_normal"):
            c = dict(self.cfg, logit_mean=0., timestep_sampling=mode)
            bins = noise_distribution(c, pr.shift_schedule(c), 2500)
            self.assertAlmostEqual(sum(bins), 100)
            for x, y in zip(bins, reversed(bins)):
                self.assertAlmostEqual(x, y)
            preview = web.summary(dict(c, shift_curve="linear", shift=2., shift_final=4.), [{}])["noise_bins"]
            self.assertAlmostEqual(sum(preview), 100)
            self.assertGreater(sum(preview[20:]), 50)

    def test_empty_text_cache_and_joint_dropout(self):
        index = self.root / "index.json"
        for name, shape in [("text", (2, 53248)), ("empty", (1, 53248)), ("latent", (128, 2, 2))]:
            save_file({"value": torch.zeros(shape, dtype=torch.bfloat16)}, self.root / name)
        row = dict(text="text", target="latent", refs=["latent"], source_size=[32, 32], ref_sizes=[[32, 32]])
        meta = dict(format=data.FORMAT, geometry=data.NATIVE, examples=[row])
        index.write_text(json.dumps(meta))
        self.assertFalse(pr.cache_valid(index, 1, True, dropout=True))
        index.write_text(json.dumps(dict(meta, empty_text="empty")))
        self.assertTrue(pr.cache_valid(index, 1, True, dropout=True))
        rows = data.load_index(index)
        def batches(p):
            return list(data.conditioned_batches(rows, [(i, 0) for i in range(12)], 3, p))
        self.assertEqual(batches(0)[0][1][0], rows[0])
        self.assertEqual(batches(1)[0][1][0], (rows.empty_text, rows[0][1]))
        self.assertEqual(batches(.5), batches(.5))
        self.assertEqual(sorted(i for positions, _ in batches(.5) for i in positions), list(range(12)))
        self.assertEqual({len(items[0]) for _, items in batches(.5)}, {2, 3})

    def test_ema_filename_and_conflicts(self):
        for name, expected in [("personaje_12", "personaje_12_ema"),
                               ("mi_personaje_007", "mi_personaje_007_ema"),
                               ("mi_personaje", "mi_personaje_ema")]:
            for by_epoch, unit in [(True, "epoch"), (False, "steps")]:
                with self.subTest(name=name, unit=unit):
                    cfg = dict(self.cfg, include=[name], lora_by_epoch=by_epoch)
                    output = pr.lora_output(cfg)
                    suffix = f"_{unit}_0000000060.safetensors"
                    self.assertEqual(output.file(60).name, name + suffix)
                    avg = output.averaged().file(60)
                    self.assertEqual(avg, pr.OUTPUT / "ideogram4.6" / name / "lora/ema" / (expected + suffix))
                    avg.parent.mkdir(parents=True, exist_ok=True)
                    avg.touch()
                    self.assertEqual(output.conflict([60], include_ema=True), avg)
                    self.assertIsNone(output.conflict([60]))

    def test_optimizer_choices_and_native_checkpoint(self):
        worker = SimpleNamespace(world=1, rank=0, device="cpu", barrier=lambda: None)
        for name in ("adamw_adv", "adafactor"):
            c = web.config(dict(self.cfg, optimizer=name))
            self.assertLess(pr.optimizer_bytes(c), pr.optimizer_bytes(self.cfg))
            with patch.object(pr, "index_path", return_value=self.root / "cache/index.json"):
                cmd = pr.train_command(c, [{}], "test", self.root / "control")
            args = cli.parser().parse_args(cmd[4:])
            self.assertEqual(args.optimizer, name)
            self.assertEqual("--beta1" in cmd, name != "adafactor")
            layer = torch.nn.Linear(4, 3, bias=False)
            opt = build_optimizer(layer.parameters(), vars(args), backend="ideogram")
            sig = dict(optimizer=name)
            if name == "adamw_adv":
                from adv_optm.util.param_update import get_generator
                self.assertEqual(opt.state[layer.weight]["exp_avg"].dtype, torch.bfloat16)
                opt.state[layer.weight]["exp_avg"].fill_(.5)
                opt.state[layer.weight]["step"] = 10
                generator = get_generator(layer.weight.device)
                torch.rand(3, generator=generator)
            else:
                self.assertIsInstance(opt, torch.optim.Adafactor)
                self.assertNotIn("betas", opt.param_groups[0])
                opt.state[layer.weight].update(step=torch.tensor(10.), row_var=torch.ones(3, 1), col_var=torch.ones(1, 4))
            folder = pr.RUNS / name
            checkpoint.save_checkpoint(folder, layer, opt, 10, sig, worker, 10, 10)
            if name == "adamw_adv":
                expected = torch.rand(4, generator=generator)
            other = build_optimizer(layer.parameters(), vars(args), backend="ideogram")
            checkpoint.restore(folder / "checkpoints/step-00000010", layer, other, sig, worker)
            state = other.state[layer.weight]
            self.assertEqual(state["step"], 10)
            if name == "adamw_adv":
                self.assertTrue(torch.equal(torch.rand(4, generator=generator), expected))
                self.assertEqual(state["exp_avg"].dtype, torch.bfloat16)
                self.assertTrue(torch.all(state["exp_avg"] == .5))
            else:
                self.assertEqual(state["col_var"].shape, (1, 4))
                self.assertEqual(state["row_var"].shape, (3, 1))

    def test_ema_checkpoint_and_exports(self):
        worker = SimpleNamespace(world=1, rank=0, device="cpu", barrier=lambda: None)
        layer = runtime.LoRA(torch.nn.Linear(2, 2).requires_grad_(False), 1, 1.)
        opt = SimpleNamespace(state={})
        ema = checkpoint.LoRAEMA(layer, .75, cpu=True)
        self.assertEqual(set(ema.params), {"up", "down"})
        layer.up.data.fill_(4)
        ema.update()
        sig = dict(optimizer="AdamW-fp32", ema_decay=.75)
        checkpoint.save_checkpoint(pr.RUNS, layer, opt, 10, sig, worker, 10, 10, ema=ema)
        layer.up.data.zero_()
        ema.shadow[layer.up].zero_()
        checkpoint.restore(pr.RUNS / "checkpoints/step-00000010", layer, opt, sig, worker, ema=ema)
        self.assertTrue(torch.all(ema.shadow[layer.up] == 1))
        self.assertTrue(torch.all(layer.up == 4))
        output = pr.lora_output(self.cfg)
        with patch.object(runtime, "projections", return_value=[("test", SimpleNamespace(layer=layer), "layer")]):
            checkpoint.save_lora(output, layer, worker, 10, 1, ema=ema)
        raw, avg = output.file(10), output.averaged().file(10)
        self.assertEqual(avg.name, "sample_ema_steps_0000000010.safetensors")
        self.assertTrue(torch.all(load_file(raw)["test.lora_up.weight"] == 4))
        self.assertTrue(torch.all(load_file(avg)["test.lora_up.weight"] == 1))
        self.assertEqual(web.stage_path(pr.relative(avg)), avg)
        raw.unlink()
        self.assertIsNone(output.conflict([10]))
        self.assertEqual(output.conflict([10], include_ema=True), avg)
        with self.assertRaises(ValueError):
            ema.load({})
