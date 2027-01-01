"""Exact first arrival probabilities on generated routes."""

import json
import unittest

import numpy as np

from rifttrace.metrics import arrival_score, movement_score


class ArrivalTests(unittest.TestCase):
    def setUp(self):
        self.paths = np.array([
            [[0, 0], [1487, 0], [1550, 0], [1600, 0]],
            [[0, 0], [1487, 0], [14870, 14870], [14870, 14870]],
            [[10, 10], [10, 10], [10, 10], [0, 1487]],
        ], dtype=float)
        self.probs = np.zeros((3, 201))
        self.probs[np.arange(3), [2, 200, 0]] = 1
        self.keep = [True] * 3

    def test_first_settled_cell_including_upper_corner_and_final_transient(self):
        report = arrival_score(self.probs, self.paths, self.keep)
        self.assertEqual(report["correct"], 3)
        self.assertEqual(report["correct_arrivals"], 2)
        self.assertEqual(report["correct_absences"], 1)
        self.assertEqual(report["log_loss"], 0)
        self.assertEqual(report["accuracy"], 1)
        json.dumps(report, allow_nan=False)

    def test_same_destination_wrong_step_and_same_step_wrong_destination(self):
        self.probs[0, [2, 102]] = [0.3, 0.7]
        self.probs[1, [200, 199]] = [0.1, 0.9]
        report = arrival_score(self.probs, self.paths, self.keep)
        self.assertEqual(report["correct"], 1)
        self.assertAlmostEqual(report["log_loss"], -np.log(0.03) / 3)
        self.assertEqual(report["returned_log_loss"], report["log_loss"])

    def test_missing_rows_cannot_earn_credit_even_with_a_perfect_fallback(self):
        self.probs[2] = np.nan
        fallback = np.zeros(201)
        fallback[0] = 1
        report = arrival_score(self.probs, self.paths, self.keep, fallback=fallback)
        self.assertEqual((report["eligible"], report["returned"]), (3, 2))
        self.assertEqual(report["correct_absences"], 0)
        self.assertEqual(report["accuracy"], 2 / 3)
        self.assertEqual(report["log_loss"], 0)
        self.probs[:] = np.nan
        missing = arrival_score(self.probs, self.paths, self.keep)
        self.assertEqual(missing["accuracy"], 0)
        self.assertIsNone(missing["returned_log_loss"])
        self.assertAlmostEqual(missing["log_loss"], np.log(201))

    def test_zero_mass_floor_masking_and_tie_break(self):
        self.probs[0, [0, 2]] = 0.5
        self.probs[1, [0, 200]] = [1, 0]
        self.probs[2] = np.inf
        self.paths[2] = np.nan
        report = arrival_score(self.probs, self.paths, [True, True, False])
        self.assertEqual(report["correct"], 0)
        self.assertAlmostEqual(report["log_loss"], -np.log(0.5e-12) / 2)

    def test_one_hot_forecasts_agree_with_exact_route_scoring(self):
        # Enter cell zero from the cell immediately above it.
        ref = [[[0, 1487], [0, 1486], [0, 1400]]]
        p = np.zeros((1, 101))
        p[0, 1] = 1
        expected = movement_score(ref, ref, [True], tolerance=0)["arrival"]
        result = arrival_score(p, ref, [True])
        self.assertEqual(result["correct_arrivals"], expected["correct"])
        self.assertEqual(result["log_loss"], 0)

    def test_reject_invalid_probability_rows_and_fallbacks(self):
        for value in [np.nan, np.inf, -0.1, 1.1, 0.9]:
            row = self.probs[0].copy()
            row[2] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                arrival_score(row[None], self.paths[:1], [True])
            with self.assertRaises(ValueError):
                arrival_score(self.probs, self.paths, self.keep, fallback=row)
        for p in [self.probs[:, :-1], self.probs[:2], self.probs.astype(bool)]:
            with self.assertRaises(ValueError):
                arrival_score(p, self.paths, self.keep)

    def test_invalid_targets_and_masks(self):
        for mask in [[False] * 3, [True], [1, 1, np.nan]]:
            with self.assertRaises(ValueError):
                arrival_score(self.probs, self.paths, mask)
        with self.assertRaises(ValueError):
            arrival_score(self.probs, self.paths[:, :2], self.keep)
        for value in [np.nan, -1, 14871]:
            self.paths[0, 0, 0] = value
            with self.assertRaises(ValueError):
                arrival_score(self.probs, self.paths, self.keep)
