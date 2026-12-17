from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

from minimax_h3 import dataset as ds, geometry as geo, project as pr
from minimax_h3.web import H3Trainer
from minimax_h3.worker import order


def header(frames=124, width=768, height=1344, fps=24, audio=True):
    container = MagicMock()
    container.__enter__.return_value = container
    stream = NS(width=width, height=height, frames=frames, duration=frames, time_base=Fraction(1, fps),
                average_rate=fps, base_rate=fps, metadata={}, start_time=0)
    sound = NS(codec_context=NS(sample_rate=32000, channels=2), duration=round(frames / fps * 32000),
               time_base=Fraction(1, 32000), start_time=0)
    container.streams = NS(video=[stream], audio=[sound] if audio else [])
    return container


class GeometryTests(unittest.TestCase):
    def test_exact_limits(self):
        self.assertEqual(geo.TARGET_FRAMES, tuple(range(73, 346, 17)))
        self.assertEqual(geo.REFERENCE_FRAMES, tuple(range(56, 346, 17)))
        for n in range(400):
            for target, minimum in [(True, 72), (False, 48)]:
                self.assertEqual(geo.frame_error(n, target) is None, minimum <= n <= 360 and n % 17 == 5)
        self.assertIn("107 / 124", geo.frame_error(120, True))
        self.assertIn("73 / 90", geo.frame_error(74, True))
        self.assertIn("73", geo.frame_error(72, True))
        self.assertIn("345", geo.frame_error(360, True))
        self.assertFalse(geo.spatial_errors(320, 1280))
        self.assertFalse(geo.spatial_errors(1280, 320))
        self.assertTrue(geo.spatial_errors(1312, 320))
        self.assertTrue(geo.spatial_errors(1920, 1080))

    def test_short_targets_use_native_buckets_and_require_synced_audio(self):
        for frames, latents in [(73, 22), (90, 27)]:
            clip = header(frames, 512, 768)
            with patch("av.open", return_value=clip):
                geometry = ds.media(Path("short.mp4"), True)[2]
                self.assertEqual(geometry, (512, 768, frames))
                row, = geo.bucket_rows([NS(geometry=geometry)])
                self.assertEqual(row["tokens"], 16 * 24 * latents)
                clip.streams.audio[0].duration -= 3200
                with self.assertRaisesRegex(ValueError, "Audio"):
                    ds.media(Path("short.mp4"), True)
            clip.decode.assert_not_called()

    def test_single_read_reports_multiple_problems(self):
        container = header(120, 1920, 1080, 30, audio=False)
        with patch("av.open", return_value=container):
            with self.assertRaises(ValueError) as result:
                ds.media(Path("example.mp4"), True)
        for text in ("1920×1080", "30 FPS", "32 kHz", "120", "107 / 124"):
            self.assertIn(text, str(result.exception))
        container.decode.assert_not_called()

    def test_ref_can_be_short_and_silent(self):
        clip = header(56, audio=False)
        with patch("av.open", return_value=clip):
            self.assertEqual(ds.media(Path("ref.mp4"))[2], (768, 1344, 56))
            with self.assertRaises(ValueError):
                ds.media(Path("ref.mp4"), True)
        clip.demux.assert_not_called()
        clip.decode.assert_not_called()

    def test_missing_count_uses_timestamps_in_presentation_order(self):
        container = header()
        stream = container.streams.video[0]
        stream.time_base = Fraction(1, 1000)
        stream.frames, stream.duration = 0, None
        packets = [NS(size=1, pts=round(i * 1000 / 24), is_corrupt=False) for i in range(124)]
        packets[1], packets[2] = packets[2], packets[1]
        container.demux.return_value = packets
        with patch("av.open", return_value=container):
            self.assertEqual(ds.media(Path("video.mkv"), True)[2][-1], 124)
            packets[10].pts += 5
            with self.assertRaisesRegex(ValueError, "24 FPS"):
                ds.media(Path("video.mkv"), True)
            packets[10].pts = None
            with self.assertRaises(ValueError):
                ds.media(Path("video.mkv"), True)
            container.demux.return_value = []
            with self.assertRaises(ValueError):
                ds.media(Path("video.mkv"), True)
        container.decode.assert_not_called()

    def test_buckets_and_partial_batches(self):
        items = [NS(geometry=(w, h, f), key=i) for i, (w, h, f) in enumerate([
            (768, 1344, 124), (1344, 768, 124), (768, 1344, 141), (768, 1344, 124)])]
        rows = geo.bucket_rows(items)
        self.assertEqual([r["count"] for r in rows], [2, 1, 1])
        self.assertEqual(rows[0]["tokens"], 24 * 42 * 37)
        sequence = order(items, 3, 42, 1)
        groups = list(geo.microbatches(sequence, 4))
        self.assertTrue(all(len({i.geometry for i in group}) == 1 and 0 < len(group) <= 4 for group in groups))
        self.assertEqual([item for group in groups for item in group], sequence)
        self.assertCountEqual([i.key for i in sequence], list(range(4)) * 3)

    def test_dataset_only_cannot_unlock_training(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(pr, "ROOT", root))
        self.enterContext(patch.object(pr, "inventory", side_effect=AssertionError("model inventory")))
        self.enterContext(patch.object(pr, "model_key", side_effect=AssertionError("model access")))
        folder = root / "dataset"
        folder.mkdir()
        (folder / "demo.mp4").touch()
        (folder / "demo.txt").write_text("scene", encoding="utf-8")
        c, trainer = pr.defaults(), H3Trainer()
        with patch("av.open", return_value=header()):
            trainer.execute("review", c, {"dataset_only": True})
        info = trainer.summary(c, False)
        self.assertEqual(info["bucket_rows"][0]["frames"], 124)
        self.assertTrue(info["dataset_only"] and trainer.status(0)["dataset_only"])
        self.assertFalse(info["cached"] or ds.ready(c, trainer.report))
        with self.assertRaises(ValueError):
            trainer.api("settings", {"cfg": c})
        with self.assertRaises(ValueError):
            trainer.execute("cache", c, {})

    def test_invalid_reference_is_named_and_blocks_review(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(pr, "ROOT", root))
        folder = root / "dataset" / "demo.refs"
        folder.mkdir(parents=True)
        (folder.parent / "demo.mp4").touch()
        (folder / "one.mp4").touch()
        (folder / "two.mp4").touch()
        with patch("av.open", side_effect=[header(), header(60), header(108)]):
            result = ds.review(dict(pr.defaults(), mode="ref2va"), dataset_only=True)
        self.assertFalse(result.items)
        for name in ("demo.txt", "demo.refs/one.mp4", "demo.refs/two.mp4", "56 / 73"):
            self.assertIn(name, result.issues[0])
