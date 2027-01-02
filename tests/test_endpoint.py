"""Keep missing endpoint forecasts and separate movers from short displacements."""

import json
import unittest

import numpy as np

from rifttrace.metrics import endpoint_score, ranked_endpoint_score


class RankedEndpointTests(unittest.TestCase):
    def test_repeated_and_empty_slots_consume_budget(self):
        missing = [np.nan, np.nan]
        paths = [[[0, 0], missing, [450, 0]], [[0, 0], missing, [0, 0]]]
        options = [[[0, 0], [0, 0], missing], [missing, [900, 0], [0, 0]]]
        report = ranked_endpoint_score(options, paths, [1, 1])
        rows = report["by_budget"]
        self.assertEqual(report["eligible"], 2)
        self.assertEqual([r["options"] for r in rows], [1, 2, 3])
        self.assertEqual([r["returned"] for r in rows], [1, 2, 2])
        self.assertEqual([r["correct"] for r in rows], [1, 1, 2])
        self.assertEqual(rows[0]["moving"]["coverage"], 1)
        self.assertEqual(rows[0]["near_start"]["coverage"], 0)
        self.assertIsNone(rows[0]["near_start"]["returned_accuracy"])
        self.assertEqual(rows[-1]["near_start"]["coverage"], 1)
        self.assertEqual(rows[-1]["moving"]["correct"], 1)
        json.dumps(report, allow_nan=False)

    def test_confidence_is_for_the_union_of_the_first_k_forecasts(self):
        paths = [[[0, 0], [500, 0]], [[0, 0], [800, 0]]]
        options = np.array([[[0, 0], [500, 0]], [[0, 0], [100, 0]]])
        p = np.array([[0.2, 0.8], [0.4, 0.5]])
        rows = ranked_endpoint_score(options, paths, [1, 1], confidence=p)["by_budget"]
        first = endpoint_score(options[:, 0], paths, [1, 1], confidence=p[:, 0])
        self.assertEqual(rows[0], dict(options=1, **first))
        self.assertAlmostEqual(rows[1]["returned_log_loss"], -np.log(0.8 * 0.5) / 2)
        self.assertAlmostEqual(rows[1]["mean_confidence"], 0.65)
        self.assertIsNone(rows[1]["near_start"])

    def test_missing_rows_ignore_confidence_until_the_first_return(self):
        paths = [[[0, 0], [0, 0]]] * 2
        options = [[[np.nan, np.nan], [0, 0]], [[0, 0], [0, 0]]]
        p = [[np.nan, 1], [4, -1]]
        a, b = ranked_endpoint_score(options, paths, [1, 0], confidence=p)["by_budget"]
        self.assertIsNone(a["returned_log_loss"])
        self.assertEqual(b["returned_log_loss"], 0)

    def test_validate_rank_axis_and_cumulative_probability(self):
        paths = [[[0, 0], [0, 0]]]
        for shape in [(1, 2), (1, 0, 2), (1, 1, 3), (2, 1, 2)]:
            with self.assertRaises(ValueError):
                ranked_endpoint_score(np.zeros(shape), paths, [True])
        for p in ([[0.7, 0.3]], [[0.7, np.nan]], [[0, 2]], [0.9], [["0", "1"]]):
            with self.assertRaises(ValueError):
                ranked_endpoint_score(np.zeros((1, 2, 2)), paths, [True], confidence=p)


class EndpointTests(unittest.TestCase):
    def test_full_movement_loss_scores_missing_calls_without_awarding_hits(self):
        paths = [
            [[0, 0], [450, 0]], [[0, 0], [600, 0]],
            [[0, 0], [900, 0]], [[0, 0], [200, 0]],
        ]
        xy = [[0, 0], [np.nan, np.nan], [900, 0], [200, 0]]
        args = (xy, paths, [1, 1, 0, 1])
        p = [np.nan, 0.8, -1, np.nan]
        basic = endpoint_score(*args, movement_probability=p)
        self.assertNotIn("log_loss", basic["movement"])
        report = endpoint_score(*args, movement_probability=p, movement_fallback=0.25)
        moves = report["movement"]
        self.assertEqual(moves["fallback"], 0.25)
        self.assertEqual(moves["returned"], 1)
        self.assertEqual(moves["correct"], 1)
        self.assertEqual(moves["both_correct"], 0)
        self.assertAlmostEqual(moves["returned_log_loss"], -np.log(0.8))
        self.assertAlmostEqual(moves["log_loss"], -np.log(0.25 * 0.8 * 0.75) / 3)
        self.assertAlmostEqual(moves["baseline_log_loss"], -np.log(0.25**2 * 0.75) / 3)
        self.assertAlmostEqual(report["moving"]["movement"]["log_loss"], -np.log(0.2) / 2)
        stays = report["near_start"]["movement"]
        self.assertIsNone(stays["returned_log_loss"])
        self.assertAlmostEqual(stays["log_loss"], -np.log(0.75))
        json.dumps(report, allow_nan=False)

    def test_movement_fallback_is_shared_across_budgets_and_respects_the_floor(self):
        paths = [[[0, 0], [500, 0]]]
        rows = ranked_endpoint_score(
            [[[0, 0], [500, 0]]], paths, [1], movement_probability=[np.nan], movement_fallback=0
        )["by_budget"]
        self.assertEqual(rows[0]["movement"], rows[1]["movement"])
        self.assertAlmostEqual(rows[0]["movement"]["log_loss"], -np.log(1e-12))

    def test_movement_fallback_requires_probabilities_and_a_valid_prior(self):
        args = ([[0, 0]], [[[0, 0], [500, 0]]], [1])
        with self.assertRaises(ValueError):
            endpoint_score(*args, movement_fallback=0.4)
        for p in (True, "0.5", np.nan, -0.1, np.inf, 1.1, [0.5]):
            with self.subTest(p=p), self.assertRaises(ValueError):
                endpoint_score(*args, movement_probability=[0.7], movement_fallback=p)

    def test_correct_location_and_movement_must_coincide(self):
        paths = [[[0, 0], [np.nan, np.nan], [450, 0]]] * 4
        paths.append([[0, 0], [800, 0], [0, 0]])
        xy = [[0, 0], [451, 0], [np.nan, np.nan], [450, 0], [0, 0]]
        report = endpoint_score(xy, paths, [1] * 5, movement_probability=[0.5, 0.2, 0.8, np.nan, 0])
        self.assertEqual(report["correct"], 4)
        self.assertIsNone(report["returned_log_loss"])
        moves = report["moving"]["movement"]
        self.assertEqual(moves["returned"], 3)
        self.assertEqual(moves["correct"], 2)
        self.assertEqual(moves["accuracy"], 0.5)
        self.assertAlmostEqual(moves["returned_log_loss"], -np.log(0.5 * 0.2 * 0.8) / 3)
        self.assertEqual(moves["both_returned"], 2)
        self.assertEqual(moves["both_correct"], 1)
        self.assertEqual(moves["both_coverage"], 0.25)
        self.assertEqual(report["near_start"]["movement"]["both_correct"], 1)
        self.assertEqual(report["movement"]["both_coverage"], 2 / 5)
        json.dumps(report, allow_nan=False)

    def test_movement_call_is_fixed_across_endpoint_budgets(self):
        paths = [[[0, 0], [600, 0]], [[0, 0], [0, 0]]]
        xy = [[[0, 0], [600, 0]], [[0, 0], [0, 0]]]
        rows = ranked_endpoint_score(
            xy, paths, [1, 1], confidence=[[0.1, 0.5], [1, 1]], movement_probability=[0.8, 0.7]
        )["by_budget"]
        self.assertEqual([r["movement"]["both_correct"] for r in rows], [0, 1])
        self.assertEqual([r["movement"]["correct"] for r in rows], [1, 1])
        self.assertAlmostEqual(rows[1]["returned_log_loss"], -np.log(0.5) / 2)
        self.assertAlmostEqual(rows[1]["movement"]["returned_log_loss"], -np.log(0.8 * 0.3) / 2)

    def test_optional_movement_scores_respect_eligibility(self):
        paths = [[[0, 0], [0, 0]]] * 2
        args = ([[0, 0], [0, 0]], paths, [1, 0])
        self.assertNotIn("movement", endpoint_score(*args))
        r = endpoint_score(*args, movement_probability=[np.nan, -1])
        self.assertIsNone(r["moving"])
        self.assertEqual(r["movement"]["both_coverage"], 0)
        self.assertIsNone(r["movement"]["returned_log_loss"])
        for p in (0.5, [0], [[0], [0]], ["0", "1"], [np.inf, 0], [-0.01, 1], [1.01, 0]):
            with self.assertRaises(ValueError):
                endpoint_score(*args, movement_probability=p)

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
