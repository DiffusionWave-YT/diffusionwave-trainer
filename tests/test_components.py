import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ideogram46_trainer import web
from ideogram46_trainer import adapters
from ideogram46_trainer.gui import project as ide
from krea2 import project as krea
from minimax_h3 import project as h3
from minimax_h3.web import source
from trainer_app.server import Trainer
from trainer_app.weights import check_name


def fixture(folder, name, tensors, count=0):
    folder.mkdir(parents=True, exist_ok=True)
    values = dict(tensors)
    for i in range(count - len(values)):
        values[f"extra.{i}"] = (1,)
    data = {key: dict(dtype="BF16", shape=shape, data_offsets=[0, 0]) for key, shape in values.items()}
    encoded = json.dumps(data).encode()
    (folder / name).write_bytes(len(encoded).to_bytes(8, "little") + encoded)


class Components(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for module in (krea, ide, h3):
            self.enterContext(patch.object(module, "ROOT", self.root))
        self.enterContext(patch.object(ide, "RUNS", self.root / "runs"))
        self.router = Trainer()

    def test_krea_selection_and_profile(self):
        def call(action, **kw):
            return self.router.api(action, dict(model="krea2", **kw))
        c = call("init")["cfg"]
        folder = self.root / c["models"]
        for spec in krea.SPECS:
            fixture(folder, c[spec.key], spec.tensors, spec.count)
        dit = krea.SPECS[0]
        c["dit_file"] = "DiT alternativo.safetensors"
        fixture(folder, c["dit_file"], dit.tensors, dit.count)
        (folder / "broken.safetensors").write_bytes(b"bad")
        rows = call("summary", cfg=c)["selectors"]
        self.assertEqual([len(r["options"]) for r in rows], [2, 1, 1])
        self.assertTrue(call("models", cfg=c))
        call("save", cfg=c, name="sample")
        self.assertEqual(call("open", name="sample"), c)
        self.assertEqual(call("profiles"), ["sample.toml"])
        for bad in (dict(c, dit_file=c["vae_file"]), dict(c, models="../outside"), dict(c, vae_file="missing.safetensors")):
            with self.assertRaises(ValueError):
                call("models", cfg=bad)
        with self.assertRaises(ValueError):
            call("train", cfg=c)

    def test_ideogram_commands_and_legacy(self):
        c = ide.defaults()
        old = {k: v for k, v in c.items() if k not in ide.FILE_DEFAULTS}
        self.assertEqual(ide.adapter_name(web.config(dict(old, adapter=2))), ide.AUX[2])
        folder = self.root / c["models"]
        for spec in ide.COMPONENTS[:-1]:
            c[spec.key] = spec.key + ".safetensors"
            fixture(folder, c[spec.key], spec.tensors, spec.count)
        c.update(adapter_file="helper.safetensors", adapter=2, include=["demo"])
        tensors = {}
        for prefix, (_, name) in ide.phases.TARGETS.items():
            width, height = ide.phases.SHAPES[name]
            tensors[prefix + ".lora_down.weight"] = (4, width)
            tensors[prefix + ".lora_up.weight"] = (height, 4)
            tensors[prefix + ".alpha"] = ()
        fixture(folder, c["adapter_file"], tensors)
        self.assertEqual(ide.selectors(c)[-1]["options"][0]["variant"], 2)
        ide.validate_models(c)
        with self.assertRaises(ValueError):
            ide.validate_models(dict(c, adapter=1))
        args = ide.prepare_command(c, [{}])
        for key in ("text_encoder_file", "vae_file"):
            self.assertIn("--" + key.replace("_", "-") + "=" + c[key], args)
            changed = dict(c, **{key: "copy.safetensors"})
            (folder / changed[key]).write_bytes((folder / c[key]).read_bytes())
            self.assertNotEqual(ide.index_path(c, [{}]), ide.index_path(changed, [{}]))
            self.assertNotEqual(web.cache_selection(c), web.cache_selection(changed))
        cmd = ide.train_command(c, [{}], "test", self.root / "control")
        for flag, key in [("--weights", "dit_file"), ("--adapter", "adapter_file")]:
            self.assertEqual(cmd[cmd.index(flag) + 1], c["models"] + "/" + c[key])
        with self.assertRaises(ValueError):
            web.config(dict(c, dit_file="../other.safetensors"))

    def test_ostris_selector_and_profile(self):
        self.enterContext(patch.object(ide, "PROFILES", self.root / "profiles"))
        c = dict(ide.defaults(), include=["demo"], adapter=3, strength=0.75, adapter_file="renamed.safetensors")
        folder = self.root / c["models"]
        for spec in ide.COMPONENTS[:-1]:
            fixture(folder, c[spec.key], spec.tensors, spec.count)
        tensors = {}
        for i in range(34):
            for name, shape in {"attention.qkv": (4608, 13824), "attention.o": (4608, 4608),
                                "feed_forward.w1": (4608, 12288), "feed_forward.w2": (12288, 4608),
                                "feed_forward.w3": (4608, 12288), "adaln_modulation": (512, 18432)}.items():
                prefix = f"diffusion_model.layers.{i}.{name}"
                tensors[prefix + ".lora_A.weight"] = (32, shape[0])
                tensors[prefix + ".lora_B.weight"] = (shape[1], 32)
        fixture(folder, c["adapter_file"], tensors)
        key = "diffusion_model.layers.33.adaln_modulation.lora_B.weight"
        fixture(folder, "wrong.safetensors", dict(tensors, **{key: (4608, 32)}))
        tensors.pop(key)
        fixture(folder, "partial.safetensors", tensors)
        options = self.router.api("summary", dict(cfg=c, weights=True))["selectors"][-1]["options"]
        self.assertEqual([(o["name"], o["variant"]) for o in options], [(c["adapter_file"], 3)])
        self.assertTrue(self.router.api("models", dict(cfg=c)))
        for invalid in (dict(adapter=1), dict(adapter_file="partial.safetensors"), dict(adapter_file="wrong.safetensors")):
            with self.assertRaises(ValueError):
                ide.validate_adapter(dict(c, **invalid))
        self.router.api("save", dict(cfg=c, name="ostris"))
        self.assertEqual(self.router.api("open", dict(name="ostris")), c)
        self.assertEqual(ide.adapter_name(dict(c, adapter_file="")), "ostris_ideogram46_training_adapter_v1.safetensors")
        plain = dict(c, adapter=0, adapter_file="")
        self.assertEqual(web.cache_selection(c), web.cache_selection(plain))
        self.assertEqual(ide.parameters(c), ide.parameters(plain))
        self.assertEqual((ide.resident(c) - ide.resident(plain)) * 1024, 201.875)
        cmd = ide.train_command(c, [{}], "test", self.root / "control")
        self.assertEqual(cmd[cmd.index("--adapter") + 1], c["models"] + "/" + c["adapter_file"])
        self.assertEqual(cmd[cmd.index("--strength") + 1], "0.75")
        self.assertEqual(ide.official_lora(c)["adapter"], 0)
        self.assertEqual(adapters.LABELS[3], "Ostris V1")

    def test_h3_selection_and_legacy(self):
        c = dict(h3.defaults(), mode="ref2va")
        old = {k: v for k, v in c.items() if k not in h3.FILE_DEFAULTS}
        self.assertEqual(h3.config(old), c)
        folder = self.root / c["models"]
        for name, spec in h3.NATIVE_SPECS.items():
            filename = name + ".safetensors"
            fixture(folder, filename, spec.tensors)
            changed = h3.config(dict(c, **{spec.key: filename}))
            self.assertEqual(h3.files(changed, name)[0], folder / filename)
            self.assertNotEqual(source(c), source(changed))
        self.assertEqual([len(s["options"]) for s in h3.selectors(c)], [1]*5)
        alternate = h3.config(dict(c, mode="t2va", transformer_folder="alternative"))
        self.assertEqual(h3.files(alternate, "transformer")[0], folder / "alternative/config.json")
        self.assertNotIn("adapter_v3", h3.selected(alternate))
        for invalid in ("../x", "x/y", "x\\y", ".", "C:bad", "/tmp", ""):
            with self.assertRaises(ValueError):
                h3.config(dict(c, vae_folder=invalid))
            with self.assertRaises(ValueError):
                check_name(invalid)
        with self.assertRaises(ValueError):
            h3.config(dict(c, text_encoder_file="other.bin"))
