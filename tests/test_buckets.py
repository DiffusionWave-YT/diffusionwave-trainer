import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from ideogram46_trainer.geometry import NATIVE, bucket_key, bucket_size, epoch_order
from ideogram46_trainer.dataset import inspect_dataset, image_header


class GeometryTest(unittest.TestCase):
    def test_target_and_ordered_references(self):
        with self.assertRaises(ValueError):
            bucket_size((1440, 1800))
        self.assertEqual(bucket_size((1440, 1920)), (1440, 1920))
        row = dict(source_size=[16, 80], refs=["a", "b"], ref_sizes=[[64, 96], [64, 32]])
        self.assertEqual(bucket_key(row), ((16, 80), (64, 96), (64, 32)))
        row["ref_sizes"].pop()
        with self.assertRaises(ValueError):
            bucket_key(row)

    def test_exif(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.jpg"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (127, 200)).save(path, exif=exif)
            self.assertEqual(image_header(path)[:3], ((127, 200), True, 6))

    def test_order_keeps_singletons_and_determinism(self):
        groups = {1: [0, 3, 5], 2: [4], 3: [1, 2]}
        for seed in range(20):
            order = epoch_order(6, groups, seed)
            self.assertEqual(sorted(order), list(range(6)))
            self.assertEqual(order, epoch_order(6, groups, seed))
            for group in groups.values():
                indices = [order.index(k) for k in group]
                self.assertEqual(max(indices) - min(indices), len(group) - 1)
            legacy = list(range(6))
            random.Random(seed).shuffle(legacy)
            self.assertEqual(legacy, epoch_order(6, {}, seed))

    @unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("torch", "safetensors")),
                         "Requires safetensors and torch on CPU")
    def test_index_checks_actual_shapes(self):
        import torch
        from safetensors.torch import save_file
        from ideogram46_trainer.data import FORMAT, load_index
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "index.json"
            for key, dims in [("text", (1, 53248)), ("image", (128, 2, 3)), ("ref", (128, 2, 4))]:
                save_file({"value": torch.zeros(dims, dtype=torch.bfloat16)}, root / key)
            row = dict(text="text", target="image", source_size=[48, 32], refs=["ref"], ref_sizes=[[64, 32]])
            index = dict(format=FORMAT, geometry=NATIVE, examples=[row])
            path.write_text(json.dumps(index))
            self.assertEqual(load_index(path).buckets, {((48, 32), (64, 32)): [0]})
            for old in ("native-edge-v1", None):
                path.write_text(json.dumps(dict(index, geometry=old)))
                with self.assertRaises(ValueError):
                    load_index(path)
            row["source_size"] = [17, 33]
            path.write_text(json.dumps(index))
            with self.assertRaises(ValueError):
                load_index(path)

    @unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("numpy", "torch", "safetensors")),
                         "Requires the local cache dependencies")
    def test_preflight_before_hashing(self):
        from ideogram46_trainer import prepare
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "person").mkdir()
            path = root / "person" / "source.png"
            Image.new("RGB", (33, 17)).save(path)
            path.with_suffix(".txt").write_text("example", encoding="utf-8")
            cfg = SimpleNamespace(data=root, models=root, size=0, include=[], reviewed_index=None)
            with patch.object(prepare, "digest", side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, "33 × 17"):
                    prepare.plan(cfg)
            Image.new("RGB", (48, 32)).save(path)
            with patch.object(prepare, "digest", return_value="stub"):
                index, _, jobs = prepare.plan(cfg)
            self.assertEqual(index["geometry"], NATIVE)
            self.assertEqual(index["dataset"], "person")
            self.assertEqual(bucket_key(index["examples"][0]), ((48, 32),))
            self.assertEqual(len(jobs), 1)

    def test_headers_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "sample"
            folder.mkdir()
            for fmt in ("png", "webp", "jpg"):
                Image.new("RGB", (32, 48)).save(folder / f"{fmt}.{fmt}")
                (folder / f"{fmt}.txt").write_text("example")
            with patch.object(Image.Image, "load", side_effect=AssertionError):
                result = inspect_dataset(root)
            self.assertEqual(result.issues, [])
            self.assertEqual(result.checked, 3)
            self.assertEqual(len(result.items), 3)
            self.assertIsNone(inspect_dataset(root, cancelled=lambda: True))

    def test_folders_only_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "rows.txt"
            file.write_text("sample")
            with self.assertRaisesRegex(ValueError, "carpeta"):
                inspect_dataset(file)
            folder = root / "sample"
            folder.mkdir()
            Image.new("RGBA", (32, 32)).save(folder / "alpha.png")
            (folder / "orphan.txt").write_text("caption")
            reasons = " ".join(inspect_dataset(root).issues)
            for reason in ("RGB", "orphan", "Falta"):
                self.assertIn(reason, reasons)
