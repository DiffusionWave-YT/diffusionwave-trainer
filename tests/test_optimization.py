import unittest

from ideogram46_trainer.optimization import CURVES, learning_rate, optimization_signature, shifted_sigma
from ideogram46_trainer.optimization import SHIFT_DEFAULTS, ShiftSchedule


class CurveTest(unittest.TestCase):
    def test_shift_modes_and_preview(self):
        for mode, midpoint in dict(constant=2., linear=1.25, cosine=1.25, exponential=1., staged=1.).items():
            with self.subTest(mode=mode):
                c = dict(SHIFT_DEFAULTS, shift_curve=mode, shift=2.)
                schedule = ShiftSchedule.from_config(c)
                self.assertEqual(schedule.value(0, 1), 2.)
                values = [schedule.value(i, 101) for i in range(101)]
                self.assertEqual(values[0], 2.)
                self.assertEqual(values[-1], 2. if mode == "constant" else .5)
                self.assertAlmostEqual(values[50], midpoint)
                self.assertEqual(values, sorted(values, reverse=True))
                points = schedule.preview(101)
                self.assertEqual(points[0], [0, values[0]])
                self.assertEqual(points[-1], [1, values[-1]])
                self.assertLessEqual(len(schedule.preview(10_000_000)), 205)
                if mode == "staged":
                    self.assertEqual(values[24:26], [2., 1.5])
                    self.assertEqual(points[1:3], [[.25, 2.], [.25, 1.5]])
                if mode == "cosine":
                    self.assertAlmostEqual(values[25], 1.78033008589)

    def test_shift_window_and_invalid_settings(self):
        cfg = dict(SHIFT_DEFAULTS, shift_curve="linear", shift=.5, shift_final=2.,
                   shift_start_percent=25, shift_end_percent=75)
        curve = ShiftSchedule.from_config(cfg)
        self.assertEqual([curve.value(i, 9) for i in (0, 2, 4, 6, 8)], [.5, .5, 1.25, 2., 2.])
        for change in (dict(shift_start_percent=75), dict(shift_end_percent=101),
                       dict(shift_curve="staged", shift_stages=[]), dict(shift_curve="missing"),
                       dict(shift_stages=[[50, 1], [50, .8]]), dict(shift_stages=[[25, True]]),
                       dict(shift_stages=[[20, float("nan")]]), dict(shift_stages=[[0, 2]]),
                       dict(shift_final=0), dict(shift=-1), dict(shift_stages=[42])):
            with self.assertRaises(ValueError):
                ShiftSchedule.from_config(dict(cfg, **change))

    def test_endpoints(self):
        for name in CURVES:
            with self.subTest(curve=name):
                self.assertEqual(learning_rate(0, 1, .1, name, 0, 0), .1)
                values = [learning_rate(i, 11, 1., name, 3, 10, .1) for i in range(11)]
                self.assertEqual(values[:3], [1/3, 2/3, 1.])
                self.assertAlmostEqual(values[-1], 1. if name == "constant" else .1)
                self.assertEqual(values[2:], sorted(values[2:], reverse=True))
                self.assertEqual(learning_rate(0, 11, 1., name, 0, 0), 1.)
        self.assertAlmostEqual(learning_rate(1, 5, 1., "linear", 0, 0), .75)
        self.assertAlmostEqual(learning_rate(1, 5, 1., "cosine", 0, 0), .8535533905932737)
        self.assertAlmostEqual(learning_rate(1, 5, 1., "quadratic", 0, 0), .5625)
        with self.assertRaises(ValueError):
            learning_rate(0, 10, 1., "constant", 10, 10)

    def test_exponential_absolute_rates(self):
        for first, last in [(1e-4, 1e-6), (1e-6, 1e-4), (1e-5, 1e-5)]:
            values = [learning_rate(i, 5, first, "exponential", 0, 0, last) for i in range(5)]
            self.assertEqual((values[0], values[-1]), (first, last))
            self.assertAlmostEqual(values[2], 1e-5, places=14)
            for a, b in zip(values, values[1:]):
                self.assertAlmostEqual(b/a, (last/first)**.25)
        for invalid in (0., -1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                learning_rate(0, 5, 1e-4, "exponential", 2, 10, invalid)
        self.assertEqual(optimization_signature("adamw", "exponential", 0, 50, 1., 5, 1e-6),
                         dict(optimizer="AdamW-fp32", lr_curve="exponential", lr_final=1e-6, lr_steps=5))

    def test_signature_and_shift(self):
        self.assertEqual(optimization_signature("adamw", "constant", 0, 10, 1., 12),
                         {"optimizer": "AdamW-fp32"})
        opt = optimization_signature("adamw8bit", "cosine", 3, 0, 1.5, 12)
        self.assertEqual(opt, dict(optimizer="adamw8bit", lr_curve="cosine", lr_end_percent=0,
                                   lr_steps=12, warmup=3, shift=1.5))
        self.assertEqual(shifted_sigma(.4, 1), .4)
        self.assertAlmostEqual(shifted_sigma(.5, 2), 2/3)
        self.assertAlmostEqual(shifted_sigma(.5, .5), 1/3)
        for s in (.1, .25, .9):
            self.assertAlmostEqual(shifted_sigma(shifted_sigma(s, 3), 1/3), s)
