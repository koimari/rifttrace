import unittest

import numpy as np

from rifttrace.metrics import radius_score


class RadiusScoreTests(unittest.TestCase):
    def setUp(self):
        self.xy = np.array([[[300, 400], [100, 0], [np.nan, 5], [0, 0]]])
        self.target = np.zeros_like(self.xy)
        self.mask = [[True, True, True, False]]

    def report(self, radii, **kwargs):
        return radius_score(self.xy, self.target, self.mask, radii, **kwargs)

    def test_distinguishes_fixed_accuracy_from_region_coverage(self):
        report = self.report([[500, 50, np.nan, np.nan]])
        self.assertEqual(report["eligible"], 3)
        self.assertEqual(report["returned"], 2)
        self.assertEqual(report["covered"], 1)
        self.assertEqual(report["coverage"], 1 / 3)
        self.assertEqual(report["returned_coverage"], 0.5)
        self.assertEqual(report["mean_radius"], 275)
        self.assertAlmostEqual(report["quantile_loss"], 20)
        wide = self.report(600)
        self.assertEqual(wide["covered"], 2)
        self.assertEqual(wide["coverage"], 2 / 3)
        for result in (report, wide):
            self.assertEqual(result["correct_at_450"], 1)
            self.assertEqual(result["coverage_at_450"], 1 / 3)

    def test_loss_charges_for_excess_radius_too(self):
        self.assertAlmostEqual(self.report(200, level=0.75)["quantile_loss"], 125)
        self.assertGreater(self.report(5000)["quantile_loss"], self.report(500)["quantile_loss"])
        self.assertEqual(self.report(0)["covered"], 0)

    def test_no_returns(self):
        self.xy[:] = np.nan
        report = self.report([[np.nan] * 4])
        for key in ("covered", "coverage", "returned", "coverage_at_450"):
            self.assertEqual(report[key], 0)
        for key in ("returned_coverage", "mean_radius", "quantile_loss"):
            self.assertIsNone(report[key])

    def test_rejects_ambiguous_or_absent_radii(self):
        for value in (False, "450", -1, np.inf, np.nan, [100], [100] * 4, [[1, np.nan, 0, 0]]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.report(value)

    def test_level_is_an_interior_probability(self):
        for level in (True, 0, 1, np.inf, np.nan, [0.9], "0.8"):
            with self.subTest(level=level), self.assertRaises(ValueError):
                self.report(450, level=level)
