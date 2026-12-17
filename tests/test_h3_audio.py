from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

from minimax_h3 import audio, dataset as ds, project as pr
from minimax_h3.web import H3Trainer


class AudioTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(pr, "ROOT", self.root))

    def wav(self, name, rate=48000, channels=2):
        path = self.root / name
        x = (10000 * np.sin(np.arange(2 * rate) * 880 * np.pi / rate)).astype("<i2")
        with wave.open(str(path), "wb") as stream:
            stream.setparams((channels, 2, rate, 0, "NONE", ""))
            stream.writeframes(x.tobytes() if channels == 1 else np.stack([x, -x], axis=1).tobytes())
        return path

    def test_parallel_repair_and_reverify(self):
        stereo, mono = self.wav("one.wav"), self.wav("two.wav", 44100, 1)
        originals = {p: p.read_bytes() for p in (stereo, mono)}
        scan = audio.Scan()
        for path in originals:
            with self.assertRaisesRegex(ValueError, "32000"):
                ds.media(path, scan=scan)
        self.assertEqual(len(scan.pending), 2)
        events = []
        failures = audio.repair(scan.pending, lambda *args: events.append(args), lambda: False)
        self.assertEqual(events, [(0, 2, 0), (1, 2, 0), (2, 2, 0)])
        self.assertFalse(failures)
        verified = audio.Scan()
        for path, content in originals.items():
            self.assertEqual(path.read_bytes(), content)
            self.assertEqual(ds.media(path, scan=verified), ("audio", 2., ()))
            samples = audio.corrected(path).numpy()
            self.assertEqual(samples.shape, (2, 64000))
            np.testing.assert_allclose(samples[0], samples[1] if path == mono else -samples[1], atol=1e-6)
        self.assertFalse(verified.pending)
        self.assertEqual(len(verified.applied), 2)
        with patch("av.open", side_effect=AssertionError("unnecessary decode")):
            audio.convert(scan.pending[0], lambda: False)
        scan.pending[0].destination().write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "32000"):
            ds.media(stereo, scan=verified)

    def test_original_change_cancel_and_bad_audio(self):
        path = self.wav("changed.wav")
        track = audio.Track.identify(path, 2)
        audio.convert(track, lambda: True)
        self.assertFalse(track.destination().exists())
        path.write_bytes(b"replaced")
        failed = audio.repair([track], lambda *_: None, lambda: False)
        self.assertIn("changed.wav", failed[0])
        self.assertFalse(track.destination().exists())
        scan = audio.Scan()
        self.assertFalse(scan.check(path, 48000, 6, 2))
        self.assertFalse(scan.pending)

    def test_review_required_and_no_automatic_unlock(self):
        trainer = H3Trainer()
        cfg = pr.defaults()
        with self.assertRaises(ValueError):
            trainer.api("audio", {"cfg": cfg, "confirmed": True})
        track = audio.Track.identify(self.wav("one.wav"), 2)
        trainer.report = ds.Report([], ["error"], "key", "weights", (track,))
        trainer.active, trainer.job, trainer.result = cfg, "review", "issues"
        with self.assertRaises(ValueError):
            trainer.api("audio", {"cfg": cfg, "confirmed": True, "revision": 99})
        trainer.execute("audio", cfg, {})
        self.assertEqual(trainer.result, "audio_done")
        self.assertEqual(trainer.progress, (1, 1))
        self.assertIsNone(trainer.report_for(cfg))
        with self.assertRaises(ValueError):
            trainer.api("settings", {"cfg": cfg})
