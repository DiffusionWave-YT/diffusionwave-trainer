import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from ideogram46_trainer.cli import parser, sample_noise
from ideogram46_trainer.data import Stream, Examples, collate
from ideogram46_trainer.model import batch_positions, grid, rotations


class BatchTests(unittest.TestCase):
    def test_cli(self):
        for mode in ("lora", "full"):
            options = [mode, "--run", "dummy", "--index", "dummy", "--steps", "1"]
            defaults = parser().parse_args(options)
            self.assertEqual(defaults.weights.as_posix(), "models/ideogram4.6/ideogram_4.6_bf16.safetensors")
            self.assertEqual(defaults.batch_size, 1)
            self.assertEqual(parser().parse_args(options + ["--batch-size", "3"]).batch_size, 3)

    def test_layout_and_resume(self):
        rows = Examples()
        for shape, count in [(((32, 32),), 7), (((32, 32), (64, 32)), 5), (((64, 32),), 1)]:
            for _ in range(count):
                rows.buckets.setdefault(shape, []).append(len(rows))
                rows.layouts.append(shape)
                rows.append(None)
        for world in (1, 8):
            lengths, seen = [], []
            for rank in range(world):
                stream = Stream(rows, 42)
                batches = list(stream.batches(0, 13, 3, rank, world))
                lengths.append([len(part) for part in batches])
                for part in batches:
                    self.assertTrue(1 <= len(part) <= 3)
                    self.assertEqual(len({rows.layouts[i] for _, i in part}), 1)
                    seen.extend(pos for pos, _ in part)
                expected = [pair for part in batches for pair in part][6:]
                resumed = Stream(rows, 42).batches(6 * world, 7, 3, rank, world)
                self.assertEqual([pair for part in resumed for pair in part], expected)
            self.assertEqual(sorted(seen), list(range(13 * world)))
            self.assertTrue(all(sizes == lengths[0] for sizes in lengths))
            if world == 1:
                self.assertIn(3, lengths[0])

    def test_padding_keeps_text_and_reference_positions(self):
        values = {"short": torch.ones(2, 8), "long": torch.ones(4, 8), "target": torch.zeros(128, 2, 3),
                  "ref": torch.zeros(128, 2, 2)}
        rows = [("short", "target", "ref"), ("long", "target", "ref")]
        with patch("ideogram46_trainer.data.load_file", side_effect=lambda k, device: {"value": values[k]}):
            (text, target, refs), pad = collate(rows, "cpu")
            self.assertEqual(text.shape, (2, 4, 8))
            self.assertEqual(target.shape, (2, 128, 2, 3))
            self.assertEqual(refs[0].shape, (2, 128, 2, 2))
            self.assertIsNone(collate([rows[0]], "cpu")[1])
        def coords(n):
            return torch.cat([torch.arange(n)[:, None].expand(-1, 3),
                              grid(1, 1, n, "cpu"), grid(2, 3, 65536, "cpu")])
        positions, mask = batch_positions(coords(4), 5, pad)
        self.assertEqual(mask.shape, (2, 1, 1, 11))
        q = torch.randn(2, 2, 11, 8)
        grouped = F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
        for i, length in enumerate([2, 4]):
            offset = 4 - length
            single, _ = batch_positions(coords(length), length + 1, None)
            torch.testing.assert_close(rotations(positions)[0][i, offset:], rotations(single)[0][0])
            valid = q[i, :, offset:]
            torch.testing.assert_close(grouped[i, :, offset:], F.scaled_dot_product_attention(valid, valid, valid))

    def test_per_image_randomness(self):
        target = torch.zeros(3, 4, 2, 5)
        noise, levels = sample_noise(target, [5, 6, 7], 42, 1.2)
        self.assertEqual(levels.shape, (3,))
        for i in range(3):
            one, sigma = sample_noise(target[i:i+1], [5+i], 42, 1.2)
            torch.testing.assert_close(noise[i], one[0])
            torch.testing.assert_close(levels[i], sigma[0])
