import json
from pathlib import Path
import tempfile
import unittest

from ideogram46_trainer.schedule import resume_position, schedule


class ScheduleTest(unittest.TestCase):
    def test_lora_epoch_interval_is_independent(self):
        run = schedule(35, 4, 50, True, 5, True, lora_every=10)
        self.assertEqual(run.steps, 450)
        self.assertEqual(run.checkpoints, 10)
        self.assertEqual(list(run.lora_saves), [10, 20, 30, 40, 50])
        self.assertEqual([p for p in range(1751) if run.lora_due(0, p)], [350, 700, 1050, 1400, 1750])
        resumed = schedule(35, 4, 47, True, 17, False, 180, 700, lora_every=10)
        self.assertEqual(list(resumed.lora_saves), [30, 40])
        self.assertFalse(resumed.lora_due(resumed.steps, resumed.total))
        partial = schedule(35, 4, 91, False, 7, False, lora_every=10)
        self.assertEqual(partial.total, 354)
        self.assertEqual(list(partial.lora_saves), [10])
        self.assertFalse(partial.lora_due(partial.steps, partial.total))
        self.assertFalse(schedule(35, 4, 1, False, 1, False).lora_saves)

    def test_steps_and_resume_are_absolute(self):
        run = schedule(35, 4, 100001, False, 7000, False, lora_every=50000, lora_by_epoch=False)
        self.assertFalse(run.split)
        self.assertEqual(list(run.lora_saves), [50000, 100000])
        self.assertTrue(run.lora_due(50000, 200000))
        self.assertFalse(run.lora_due(49999, 199996))
        self.assertFalse(run.lora_due(run.steps, run.total))
        resumed = schedule(35, 4, 100001, False, 7000, False, 50000, 200000,
                           lora_every=50000, lora_by_epoch=False)
        self.assertEqual(list(resumed.lora_saves), [100000])
        self.assertFalse(resumed.lora_due(50000, 200000))
        mixed = schedule(35, 4, 3, True, 1, True, lora_every=10, lora_by_epoch=False)
        self.assertEqual(list(mixed.lora_saves), [10, 20])
        self.assertTrue(mixed.lora_due(10, 39))
        self.assertFalse(mixed.lora_due(9, 35))

    def test_partial_epoch_and_final_save(self):
        run = schedule(6, 4, 5, True, 2, True)
        self.assertEqual((run.steps, run.total, run.checkpoints), (10, 30, 3))
        self.assertEqual([run.batch_size(p) for p in (0, 4, 6, 10)], [4, 2, 4, 2])
        self.assertFalse(run.due(2, 6))
        self.assertTrue(run.due(4, 12))
        self.assertTrue(run.due(8, 24))
        self.assertTrue(run.due(10, 30))

    def test_resume_mid_epoch_and_legacy(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "checkpoints" / "step-00000003"
            info = dict(step=3, position=10)
            self.assertEqual(resume_position(folder, info), 10)
            (Path(root) / "config.json").write_text(json.dumps(dict(
                start=1, start_position=4, end_position=11, accumulate=4)))
            self.assertEqual(resume_position(folder, dict(step=3)), 11)
        run = schedule(6, 4, 5, True, 2, True, start=3, offset=10)
        self.assertEqual(run.batch_size(10), 2)
        self.assertEqual((run.steps, run.total, run.checkpoints), (10, 30, 3))
        self.assertTrue(run.due(4, 12))

    def test_totals_match_boundaries(self):
        for size in (1, 3, 4, 7, 16):
            for batch in (1, 2, 4, 8):
                for offset in (0, 1, size, size + 1):
                    for epochs, by_epoch in ((True, True), (True, False), (False, True), (False, False)):
                        start = int(offset > 0)
                        run = schedule(size, batch, 7, epochs, 3, by_epoch, start, offset)
                        pos, saves = offset, []
                        for step in range(start + 1, run.steps + 1):
                            amount = run.batch_size(pos)
                            if epochs or by_epoch:
                                self.assertLessEqual(pos % size + amount, size)
                            pos += amount
                            if run.due(step, pos):
                                saves.append(step)
                                if step < run.steps:
                                    self.assertEqual(pos % (size * 3) if by_epoch else step % 3, 0)
                        self.assertEqual(pos, run.total)
                        self.assertEqual(len(saves), run.checkpoints)
                        self.assertEqual(saves[-1], run.steps)
                        if epochs:
                            self.assertEqual(pos, size * 7)
                        elif not by_epoch:
                            self.assertEqual(pos, offset + (7 - start) * batch)
