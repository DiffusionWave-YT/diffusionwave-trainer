from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from ideogram46_trainer import phases
from ideogram46_trainer.checkpoint import save_checkpoint, start_stage, restore
from ideogram46_trainer.cli import parser, shift_schedule
from ideogram46_trainer.gui import project as pr
from ideogram46_trainer.runtime import LoRA
from ideogram46_trainer.web import Trainer, config, summary
from ideogram46_trainer.schedule import Numbering


class StageTests(unittest.TestCase):
    def test_shift_profile_cli_and_exact_resume(self):
        legacy = {k: v for k, v in pr.defaults().items() if k not in pr.SHIFT_DEFAULTS}
        self.assertEqual(config(legacy)["shift_curve"], "constant")
        self.assertEqual(pr.shift_schedule(pr.profile_from_values(legacy)).signature(20), {})
        for mode in ("constant", "linear", "cosine", "exponential", "staged"):
            cfg = dict(pr.defaults(), shift_curve=mode, shift=2., shift_final=.4, shift_start_percent=20,
                       shift_end_percent=80, shift_stages=[[35, 1.3], [72, .75]], steps=101)
            path = self.root / "schedule.toml"
            pr.save(path, cfg)
            self.assertEqual(pr.read(path), cfg)
            with patch.object(pr, "index_path", return_value=self.root / "cache/index.json"):
                cmd = pr.train_command(cfg, [{}], "fresh", self.root / "control")
            args = parser().parse_args(cmd[4:])
            schedule = shift_schedule(args)
            self.assertEqual(schedule.signature(101), pr.shift_schedule(cfg).signature(101))
            self.assertEqual(schedule.preview(101), summary(cfg, [{}])["shift_preview"])
        signature = dict(self.signature, **schedule.signature(101))
        save_checkpoint(pr.RUNS / "staged", self.model, self.opt, 50, signature, self.worker,
                        200, 20, base=Numbering(3000, 50))
        cfg.update(resume="runs/staged/checkpoints/step-00003050")
        plan = pr.validate_settings(cfg, 20)
        self.assertEqual(plan.start, 50)
        self.assertEqual(schedule.value(plan.start, plan.steps), 1.3)
        for change in (dict(steps=102), dict(shift_curve="linear"), dict(shift_stages=[[35, 1.2]])):
            with self.assertRaises(ValueError):
                pr.validate_settings(dict(cfg, **change), 20)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        for key, name in dict(ROOT="", RUNS="runs", OUTPUT="output").items():
            self.enterContext(patch.object(pr, key, self.root / name))
        self.worker = SimpleNamespace(rank=0, world=1, device="cpu", barrier=lambda: None)
        self.name = "lora_unet_layers_0_attention_o"
        self.signature = dict(mode="lora", schema=1, world=1, weights="dit", rank=1, alpha=2.,
                              targets=[self.name], index="low", optimizer="AdamW-fp32", lr=.0001,
                              shift=2., accumulate=4)
        self.model = torch.nn.Linear(1, 1, bias=False)
        self.model.weight.data.fill_(3)
        self.opt = SimpleNamespace(state=defaultdict(dict))
        self.opt.state[self.model.weight] = dict(step=torch.tensor(30.), exp_avg=torch.ones(1, 1),
                                                 exp_avg_sq=torch.ones(1, 1))
        save_checkpoint(pr.RUNS / "low", self.model, self.opt, 30, self.signature, self.worker, 120, 12)
        self.path = pr.RUNS / "low/checkpoints/step-00000030"
        self.model.weight.data.zero_()
        self.opt.state.clear()

    def test_stage_weights_and_optional_moments(self):
        current = dict(self.signature, index="high", shift=1., lr=.00002, accumulate=1)
        with self.assertRaises(ValueError):
            restore(self.path, self.model, self.opt, current, self.worker)
        start_stage(self.path, self.model, self.opt, current, self.worker)
        self.assertEqual(self.model.weight.item(), 3)
        self.assertFalse(self.opt.state)
        for change in (dict(weights="other"), dict(rank=3), dict(adapter="other"),
                       dict(optimizer="Adam"), dict(beta1=.7), dict(targets=[])):
            with self.assertRaises(ValueError):
                start_stage(self.path, self.model, self.opt, dict(current, **change), self.worker, True)
        start_stage(self.path, self.model, self.opt, current, self.worker, True)
        self.assertEqual(self.opt.state[self.model.weight]["step"].item(), 30)

    def test_new_plan_and_independent_resume(self):
        trainer = Trainer()
        c = trainer.api("stage", dict(cfg=pr.defaults(), path=pr.relative(self.path)))
        self.assertEqual((c["rank"], c["alpha"], c["blocks"], c["projections"]), (1, 2., [0], ["attention_o"]))
        c.update(epochs=True, steps=5, data="dataset/high", shift=1.5, lr=.00002, accumulate=1,
                 keep_optimizer=True, lora_every=1)
        pr.save(self.root / "phase.toml", c)
        self.assertEqual(pr.read(self.root / "phase.toml"), c)
        plan = pr.validate_settings(c, 12)
        self.assertEqual((plan.start, plan.steps, plan.total), (0, 60, 60))
        self.assertEqual(list(plan.lora_saves), [11, 12, 13, 14, 15])
        with patch.object(pr, "index_path", return_value=self.root / "cache/high.json"):
            cmd = pr.train_command(c, [{}] * 12, "high", self.root / "control")
        args = parser().parse_args(cmd[4:])
        self.assertTrue(args.keep_optimizer)
        self.assertEqual(args.stage_source.as_posix(), c["stage_source"])
        self.assertIsNone(args.resume)
        self.assertEqual(args.shift, 1.5)
        for change in (dict(resume=c["stage_source"]), dict(stage_source="runs/test"),
                       dict(stage_source="models/a.safetensors"), dict(stage_source="")):
            with self.assertRaises(ValueError):
                config(dict(c, **change))
        with self.assertRaises(ValueError):
            pr.validate_settings(dict(c, rank=2), 12)
        with self.assertRaises(ValueError):
            pr.validate_settings(dict(c, keep_optimizer=False, resume=c["stage_source"],
                                      stage_source="", steps=20, accumulate=4), 12)

    def test_export_import(self):
        dest = pr.OUTPUT / "low/low_epoch_0000000010.safetensors"
        dest.parent.mkdir(parents=True)
        tensors = {self.name + suffix: torch.ones(shape, dtype=torch.bfloat16)
                   for suffix, shape in zip(phases.SUFFIXES, ((1, 4608), (4608, 1)))}
        tensors[self.name + ".alpha"] = torch.tensor(2.)
        save_file(tensors, dest, metadata={"model": "ideogram_4.6", "epoch": "10", "step": "30"})
        trainer = Trainer()
        self.assertEqual(trainer.api("loras", {}), [pr.relative(dest)])
        current = pr.lora_output(dict(pr.defaults(), include=["low"]))
        self.assertIsNone(current.conflict([10]))
        avg = current.averaged().file(10)
        avg.parent.mkdir(parents=True)
        for path in (avg, current.file(10)):
            path.write_bytes(dest.read_bytes())
        other = pr.OUTPUT / "krea2/low/lora" / dest.name
        other.parent.mkdir(parents=True)
        other.write_bytes(dest.read_bytes())
        full = current.folder.parent / "finetuning" / dest.name
        full.parent.mkdir()
        full.write_bytes(dest.read_bytes())
        for invalid in (other, full):
            with self.assertRaises(ValueError):
                trainer.api("stage", dict(cfg=pr.defaults(), path=pr.relative(invalid)))
        save_file(tensors, dest.with_name("other.safetensors"), metadata={"model": "MiniMax-H3"})
        self.assertEqual(trainer.api("loras", {}), sorted(map(pr.relative, [dest, avg, current.file(10)])))
        self.assertEqual(trainer.api("files", dict(cfg=dict(pr.defaults(), include=["low"]))),
                         [dest.name, "ema/" + avg.name])
        for path in (avg, current.file(10)):
            staged = trainer.api("stage", dict(cfg=pr.defaults(), path=pr.relative(path)))
            self.assertEqual(pr.validate_settings(staged, 12).base, Numbering(30, 10))
        c = trainer.api("stage", dict(cfg=pr.defaults(), path=pr.relative(dest)))
        self.assertFalse(c["keep_optimizer"])
        self.assertEqual(pr.validate_settings(c, 12).base, Numbering(30, 10))
        with self.assertRaises(ValueError):
            pr.validate_settings(dict(c, keep_optimizer=True), 12)
        layer = LoRA(SimpleNamespace(weight=torch.empty(0), in_features=4608, out_features=4608), 1, 2.)
        with patch("ideogram46_trainer.checkpoint.projections",
                   return_value=[(self.name, SimpleNamespace(o=layer), "o")]):
            start_stage(dest, None, self.opt, self.signature, self.worker)
        self.assertTrue(torch.equal(layer.up, torch.ones_like(layer.up)))
        self.assertFalse(self.opt.state)
        save_file(tensors, dest, metadata={"model": "other"})
        with self.assertRaises(ValueError):
            phases.inspect_export(dest)

    def test_later_resume_does_not_need_parent_stage(self):
        current = dict(self.signature, index="high", shift=1., lr=.00002)
        start_stage(self.path, self.model, self.opt, current, self.worker)
        save_checkpoint(pr.RUNS / "high", self.model, self.opt, 2, current, self.worker, 8, 12,
                        base=phases.stage_numbering(self.path))
        self.path.rename(self.path.with_name("archived"))
        self.model.weight.data.zero_()
        high = pr.RUNS / "high/checkpoints/step-00000032"
        info = restore(high, self.model, self.opt, current, self.worker)
        self.assertEqual((info["step"], info["position"], self.model.weight.item()), (32, 8, 3))
        c = dict(pr.defaults(), resume=pr.relative(high), steps=2, epochs=True, lora_every=1)
        plan = pr.run_schedule(c, 12)
        self.assertEqual((plan.start, plan.offset, plan.steps), (2, 8, 6))
        self.assertEqual(list(plan.lora_saves), [11, 12])
        self.assertEqual(phases.stage_numbering(high), Numbering(32, 10))

    def test_global_numbers_from_an_existing_run_and_next_stage(self):
        import json
        path = pr.RUNS / "prior/checkpoints/step-00003000"
        path.mkdir(parents=True)
        (path / "rank-00.pt").touch()
        (path / "complete.json").write_text(json.dumps(dict(
            step=3000, epoch_size=60, position=3000, signature=self.signature)))
        c = pr.new_stage(pr.defaults(), path)
        c.update(data="dataset/demo", epochs=True, steps=5, lora_every=1, accumulate=1)
        for keep in (True, False):
            c["keep_optimizer"] = keep
            plan = pr.validate_settings(c, 60)
            self.assertEqual(list(plan.lora_saves), list(range(51, 56)))
            self.assertEqual((plan.steps, plan.total, plan.start), (300, 300, 0))
            self.assertFalse(plan.lora_due(59, 59))
            self.assertTrue(plan.lora_due(60, 60))
            result = summary(c, [{}] * 60)
            self.assertEqual(result["next_file"], "demo_epoch_0000000051.safetensors")
            self.assertEqual((result["step_base"], result["epoch_base"]), (3000, 50))
        c.update(lora_by_epoch=False, lora_every=100)
        self.assertEqual(list(pr.run_schedule(c, 60).lora_saves), [3100, 3200, 3300])
        save_checkpoint(pr.RUNS / "next", self.model, self.opt, 300, self.signature, self.worker,
                        300, 60, base=plan.base)
        next_path = pr.RUNS / "next/checkpoints/step-00003300"
        self.assertEqual(phases.stage_numbering(next_path), Numbering(3300, 55))
        c.update(stage_source=pr.relative(next_path), lora_by_epoch=True, lora_every=2)
        self.assertEqual(list(pr.run_schedule(c, 7).lora_saves), [57, 59])
