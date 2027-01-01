"""Keep missing endpoint forecasts and separate movers from short displacements."""

import json
import unittest

import numpy as np

from rifttrace.metrics import endpoint_score


class EndpointTests(unittest.TestCase):
    def test_exact_boundary_is_a_move_and_a_correct_forecast(self):
        paths = [[[0, 0], [270, 360]], [[0, 0], [0, 600]], [[0, 0], [0, 449]]]
        predictions = [[0, 0], [np.nan, np.nan], [900, 449]]
        r = endpoint_score(predictions, paths, [1, 1, 1], confidence=[0.8, np.nan, 0.7])
        self.assertEqual(r["eligible"], 3)
        self.assertEqual(r["returned"], 2)
        self.assertEqual(r["coverage"], 1 / 3)
        self.assertEqual(r["returned_accuracy"], 0.5)
        self.assertAlmostEqual(r["mean_confidence"], 0.75)
        self.assertAlmostEqual(r["returned_log_loss"], -np.log(0.8 * 0.3) / 2)
        self.assertEqual(r["moving"]["eligible"], 2)
        self.assertEqual(r["moving"]["coverage"], 0.5)
        self.assertEqual(r["moving"]["returned_accuracy"], 1.0)
        self.assertAlmostEqual(r["moving"]["returned_log_loss"], -np.log(0.8))
        self.assertEqual(r["near_start"]["correct"], 0)
        json.dumps(r, allow_nan=False)

    def test_return_to_start_and_sparse_intermediate_labels(self):
        paths = [[[0, 0], [1000, 0], [0, 0]], [[10, 0], [np.nan, np.nan], [460, 0]]]
        r = endpoint_score([[0, 0], [460, 0]], paths, [True, True])
        self.assertEqual(r["moving"]["correct"], 1)
        self.assertEqual(r["near_start"]["correct"], 1)
        self.assertIsNone(r["returned_log_loss"])

    def test_no_prediction_is_different_from_no_eligible_player(self):
        paths = [[[0, 0], [500, 0]], [[np.nan, np.nan], [0, 0]]]
        r = endpoint_score([[None, None], [0, 0]], paths, [1, 0], confidence=[0, 2])
        self.assertEqual(r["moving"]["coverage"], 0)
        self.assertIsNone(r["moving"]["returned_accuracy"])
        self.assertIsNone(r["moving"]["returned_log_loss"])
        self.assertIsNone(r["near_start"])
        json.dumps(r, allow_nan=False)

    def test_validate_aligned_arrays_and_only_score_known_targets(self):
        xy = [[0, 0]]
        paths = [[[0, 0], [500, 0]]]
        for invalid in ([[[0, 0]]], [[[np.nan, 0], [0, 0]]], [[[0, 0], [0, np.inf]]]):
            with self.assertRaises(ValueError):
                endpoint_score(xy, invalid, [1])
        for mask in ([0], [True, True], ["False"]):
            with self.assertRaises(ValueError):
                endpoint_score(xy, paths, mask)
        with self.assertRaises(ValueError):
            endpoint_score([0, 0], paths, [1])
        for confidence in (0.5, [1.01], [np.nan], ["0.3"]):
            with self.assertRaises(ValueError):
                endpoint_score(xy, paths, [1], confidence=confidence)
