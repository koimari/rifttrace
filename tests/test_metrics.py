"""Confidence checks on synthetic champion positions."""

import json
import unittest

import numpy as np

from rifttrace.metrics import calibration, score


class SwapTests(unittest.TestCase):
    def setUp(self):
        self.target = np.array([[[0, 0], [1200, 0], [2400, 0], [3600, 0]]])
        self.xy = np.array([[[1200, 0], [1200, 0], [np.nan, np.nan], [3600, 0]]])
        self.fighters = [[True, False, True, False]]

    def test_fighter_can_be_mistaken_for_a_bystander(self):
        subset = score(self.xy, self.target, self.fighters)
        result = score(self.xy, self.target, self.fighters, alive=[[True] * 4])
        self.assertEqual(subset["swap_rate"], 0)
        self.assertEqual(result["swap_rate"], 1)
        self.assertEqual(result["eligible"], 2)
        self.assertEqual(result["returned"], 1)
        self.assertEqual(result["coverage"], 0)

    def test_dead_or_correct_matches_do_not_count(self):
        self.assertEqual(score(self.xy, self.target, self.fighters, alive=self.fighters)["swap_rate"], 0)
        self.target[0, 0] = [750, 0]
        result = score(self.xy, self.target, self.fighters, alive=[[True] * 4])
        self.assertEqual(result["swap_rate"], 0)
        self.assertEqual(result["coverage"], 0.5)

    def test_invalid_comparison_set(self):
        for bad in ([True] * 4, [[False, True, True, True]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                score(self.xy, self.target, self.fighters, alive=bad)
        target = self.target.astype(float)
        target[0, 1] = np.nan
        with self.assertRaises(ValueError):
            score(self.xy, target, self.fighters, alive=[[True] * 4])


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.target = np.zeros((1, 4, 2))
        self.xy = np.array([[[450, 0], [0, 451], [np.nan, np.nan], [0, 0]]])
        self.mask = np.array([[True, True, True, False]])
        self.p = np.array([[0.8, 0.6, 0, np.nan]])

    def test_miss_counts_in_coverage_but_has_no_forecast(self):
        report = calibration(self.xy, self.target, self.mask, self.p)
        baseline = score(self.xy, self.target, self.mask)
        for key in ("correct", "eligible", "returned", "coverage"):
            self.assertEqual(report[key], baseline[key])
        self.assertEqual(report["coverage"], 1 / 3)
        self.assertEqual(report["returned_accuracy"], 0.5)
        self.assertAlmostEqual(report["mean_confidence"], 0.7)
        self.assertAlmostEqual(report["brier"], 0.2)
        self.assertAlmostEqual(report["ece"], 0.4)
        json.dumps(report, allow_nan=False)

    def test_same_bin_compares_means_and_weights_by_count(self):
        self.xy[0, 2] = [0, 0]
        report = calibration(self.xy, self.target, self.mask, [[0.51, 0.59, 1, 0]])
        self.assertEqual(len(report["bins"]), 10)
        self.assertEqual(report["bins"][5]["count"], 2)
        self.assertAlmostEqual(report["bins"][5]["accuracy"], 0.5)
        self.assertAlmostEqual(report["ece"], 0.05 * 2 / 3)
        self.assertEqual(report["bins"][9]["count"], 1)
        self.assertIsNone(report["bins"][0]["accuracy"])

    def test_exported_float32_lower_edge_and_zero(self):
        p = np.array([[0.9, 0.0, 0, 0]], dtype=np.float32)
        report = calibration(self.xy, self.target, self.mask, p)
        self.assertEqual(report["bins"][9]["count"], 1)
        self.assertEqual(report["bins"][0]["count"], 1)
        self.assertEqual(report["returned"], 2)

    def test_no_returns(self):
        self.xy.fill(np.nan)
        report = calibration(self.xy, self.target, self.mask, np.zeros_like(self.p))
        self.assertEqual(report["coverage"], 0)
        for key in ("mean_confidence", "returned_accuracy", "brier", "ece"):
            self.assertIsNone(report[key])
        self.assertEqual(sum(row["count"] for row in report["bins"]), 0)
        json.dumps(report, allow_nan=False)

    def test_invalid_confidence_and_alignment(self):
        for bad in (np.nan, np.inf, 1.01, -0.01):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                calibration(self.xy, self.target, self.mask, [[0.2, bad, 0, 0]])
        with self.assertRaises(ValueError):
            calibration(self.xy, self.target, self.mask, self.p[0])
        with self.assertRaises(ValueError):
            calibration(self.xy, self.target, ~np.ones_like(self.mask), self.p)
