"""Alternative paths compete as whole routes on the same starting points."""

import json
import unittest

import numpy as np

from rifttrace.metrics import ranked_route_score, route_score


class RankedRouteTests(unittest.TestCase):
    def test_confidence_is_for_a_complete_route_at_each_budget(self):
        target = np.zeros((4, 2, 2))
        paths = np.zeros((4, 2, 2, 2))
        paths[0, 0, 1] = 500
        paths[0, 1, 0] = 500  # No one option gets both steps right.
        paths[1, 0, 0] = np.nan
        paths[2] = np.nan
        mask = [1, 1, 1, 0]
        p = [[0.2, 0.4], [np.nan, 0.8], [np.nan, np.nan], [2, -1]]
        result = ranked_route_score(paths, target, mask, confidence=p)
        first, second = result["by_budget"]
        self.assertEqual(first["returned"], 1)
        self.assertEqual(first["returned_accuracy"], 0)
        self.assertAlmostEqual(first["returned_log_loss"], -np.log(0.8))
        self.assertEqual(second["coverage"], 1 / 3)
        self.assertEqual(second["returned_accuracy"], 0.5)
        self.assertAlmostEqual(second["mean_confidence"], 0.6)
        self.assertAlmostEqual(second["returned_log_loss"], -np.log(0.6 * 0.8) / 2)
        single = route_score(paths[:, 0], target, mask, confidence=np.array(p)[:, 0])
        for key in ("mean_confidence", "returned_accuracy", "returned_log_loss"):
            self.assertEqual(first[key], single[key])
        json.dumps(result, allow_nan=False)

    def test_no_complete_route_has_no_returned_loss(self):
        paths = np.full((1, 1, 2), np.nan)
        row = route_score(paths, np.zeros_like(paths), [1], confidence=[np.nan])
        self.assertEqual(row["coverage"], 0)
        for key in ("returned_accuracy", "mean_confidence", "returned_log_loss"):
            self.assertIsNone(row[key])
        json.dumps(row, allow_nan=False)

    def test_invalid_cumulative_probabilities(self):
        target = np.zeros((1, 2, 2))
        paths = np.zeros((1, 2, 2, 2))
        paths[0, 1] = np.nan  # An incomplete alternative cannot lower confidence.
        for p in ([[0.4, 0.3]], [[0.4, np.nan]], [[-0.1, 0.5]], [[0.1, 1.1]],
                  [[True, True]], [0.1, 0.2], [["0", "1"]]):
            with self.subTest(p=p), self.assertRaises(ValueError):
                ranked_route_score(paths, target, [1], confidence=p)
        for p in ([[0.4]], [np.inf], [np.nan], [True], ["0.2"]):
            with self.subTest(p=p), self.assertRaises(ValueError):
                route_score(paths[:, 0], target, [1], confidence=p)

    def test_no_splicing_across_candidates(self):
        target = np.zeros((1, 2, 2))
        routes = [[[[0, 0], [451, 0]], [[451, 0], [0, 0]], [[450, 0], [0, 0]]]]
        result = ranked_route_score(routes, target, [True])
        self.assertEqual([r["correct"] for r in result["by_budget"]], [0, 0, 1])
        self.assertEqual(result["by_budget"][1]["returned"], 1)

    def test_missing_and_repeated_options_keep_their_rank(self):
        target = np.zeros((4, 3, 2))
        routes = np.zeros((4, 3, 3, 2))
        routes[0, 0, 1] = np.nan
        routes[1, :, 1] = np.inf
        routes[2, :2] = 999
        target[3] = np.nan
        mask = [True, True, True, False]
        result = ranked_route_score(routes, target, mask)
        self.assertEqual(result["eligible"], 3)
        self.assertEqual(result["by_budget"], [
            dict(options=1, returned=1, correct=0, coverage=0.0),
            dict(options=2, returned=2, correct=1, coverage=1 / 3),
            dict(options=3, returned=2, correct=2, coverage=2 / 3),
        ])
        json.dumps(result, allow_nan=False)

    def test_single_option_matches_route_score(self):
        target = np.zeros((3, 4, 2))
        routes = target.copy()
        routes[0, 1] = [101, 0]
        routes[1, 2] = np.nan
        mask = [1, 1, 1]
        base = route_score(routes, target, mask, 100)
        result = ranked_route_score(routes[:, None], target, mask, 100)
        row, = result["by_budget"]
        self.assertEqual(row["correct"], base["all_correct"])
        self.assertEqual(row["returned"], base["all_returned"])
        self.assertEqual(row["coverage"], base["coverage"])

    def test_rejects_invalid_inputs(self):
        target = np.zeros((2, 3, 2))
        paths = np.zeros((2, 2, 3, 2))
        for x, y, mask in [
            (paths[:, 0], target, [1, 1]),
            (paths, target[:1], [1, 1]),
            (paths[:, :0], target, [1, 1]),
            (paths[:, :, :0], target[:, :0], [1, 1]),
            (paths, target, [[1], [1]]),
            (paths, target, [1, np.nan]),
            (paths, target, [0, 0]),
            (paths, target + np.nan, [1, 0]),
        ]:
            with self.assertRaises(ValueError):
                ranked_route_score(x, y, mask)
        with self.assertRaises(ValueError):
            ranked_route_score(paths, target, [1, 1], -1)
