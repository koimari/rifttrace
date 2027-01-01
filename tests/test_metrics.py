"""Confidence checks on synthetic champion positions."""

import json
import unittest

import numpy as np

from rifttrace.metrics import calibration, group_score, paired_loss_interval, paired_score, score


class PairedLossTests(unittest.TestCase):
    def test_shared_calls_keep_both_predictions_and_their_own_outcomes(self):
        target = np.zeros((3, 2, 2))
        before = target.copy()
        after = target.copy()
        before[0, 0, 0] = 451
        after[1, 0, 0] = 451
        before[2, 0] = np.nan
        after[0, 1] = np.nan
        eligible = np.array([[1, 1], [1, 0], [1, 1]])
        p = np.array([[0.75, 0.9], [0.5, 0.9], [np.nan, 0.5]])
        q = np.array([[0.5, np.nan], [0.75, 0.9], [0.9, 0.5]])
        stats = paired_loss_interval(before, after, target, eligible, [1, 2, 2], p, q)
        self.assertEqual(stats["shared"], 3)
        self.assertAlmostEqual(stats["log_loss_change"], 0.0)
        self.assertAlmostEqual(stats["lower"], -np.log(2))
        self.assertAlmostEqual(stats["upper"], np.log(2) / 2)
        self.assertEqual(stats["valid_draws"], 5000)

    def test_no_shared_calls_or_only_one_block(self):
        target = np.zeros((2, 1, 2))
        after = np.full_like(target, np.nan)
        args = (target, after, target, [[1], [1]], [0, 1], [[1], [1]], [[0], [0]])
        empty = paired_loss_interval(*args)
        self.assertEqual(empty["shared"], 0)
        self.assertIsNone(empty["log_loss_change"])
        self.assertIsNone(empty["lower"])
        after[1] = 0
        one = paired_loss_interval(*args)
        self.assertAlmostEqual(one["log_loss_change"], -np.log(1e-12))
        self.assertEqual(one["contributing_blocks"], 1)
        self.assertIsNone(one["upper"])

    def test_invalid_shared_probability(self):
        target = np.zeros((1, 1, 2))
        for bad in ([[np.nan]], [[1.1]], [0.4]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "[Cc]onfidence"):
                paired_loss_interval(target, target, target, [[True]], [1], bad, [[0.2]])


class InputTests(unittest.TestCase):
    def test_unknown_eligibility_cannot_change_the_denominator(self):
        xy = np.zeros((1, 2, 2))
        for value in (np.nan, np.inf, -1, 2, "False", None):
            mask = [[True, value]]
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "mask"):
                score(xy, xy, mask)
            with self.subTest(alive=value), self.assertRaisesRegex(ValueError, "mask"):
                score(xy, xy, [[True, False]], alive=mask)
        with self.assertRaises(ValueError):
            calibration(xy, xy, [[1, np.nan]], [[1, 1]])
        self.assertEqual(score(xy, xy, [[1.0, 0.0]])["eligible"], 1)

    def test_radius_is_one_finite_nonnegative_distance(self):
        xy = np.zeros((1, 2, 2))
        mask = [[True, True]]
        for radius in (-1, np.nan, np.inf, True, [100, 200]):
            with self.subTest(radius=radius), self.assertRaisesRegex(ValueError, "radius"):
                paired_score(xy, xy, xy, mask, radius=radius)
        self.assertEqual(group_score(xy, xy, mask, radius=np.float32(0))["all_correct"], 1)


class NearbyErrorTests(unittest.TestCase):
    def test_distinguish_crossed_paths_from_two_tracks_on_one_player(self):
        target = np.array([[[0, 0], [1000, 0], [2000, 0], [3000, 0]]])
        predicted = target[:, [1, 0, 3, 3]]
        mask = [[True] * 4]
        basic = score(predicted, target, mask)
        self.assertNotIn("nearby_errors", basic)
        detail = score(predicted, target, mask, by_match=True)
        self.assertEqual(
            detail.pop("nearby_errors"),
            dict(reciprocal=2, duplicate=1, ambiguous=0, unresolved=0),
        )
        self.assertEqual(detail, basic)
        self.assertEqual(detail["swap_rate"], 3 / 4)

    def test_excluded_counterpart_cannot_confirm_a_match(self):
        target = [[[0, 0], [1000, 0], [2000, 0]]]
        for counterpart in ([0, 0], [1000, 0], [np.nan, np.nan]):
            predicted = [[[1000, 0], counterpart, [np.nan, np.nan]]]
            report = score(
                predicted, target, [[True, False, True]],
                alive=[[True] * 3], by_match=True,
            )
            self.assertEqual(report["eligible"], 2)
            self.assertEqual(report["returned"], 1)
            self.assertEqual(report["nearby_errors"]["unresolved"], 1)
            self.assertEqual(sum(report["nearby_errors"].values()), 1)
            json.dumps(report, allow_nan=False)

    def test_reciprocal_requires_unique_neighbors_in_both_directions(self):
        target = [[[0, 0], [1000, 0], [1200, 0], [3000, 0]]]
        predicted = [[[1100, 0], [0, 0], [1200, 0], [5000, 0]]]
        report = score(
            predicted, target, [[True] * 4], radius=100,
            teams=["blue", "red", "blue", "red"], by_match=True,
        )
        self.assertEqual(
            report["nearby_errors"],
            dict(reciprocal=0, duplicate=0, ambiguous=1, unresolved=1),
        )
        self.assertEqual(report["error_proximity"]["both"], 1)
        self.assertEqual(report["swap_rate"], 0.5)

    def test_no_returns(self):
        report = score([[[np.nan, 0]]], [[[0, 0]]], [[True]], by_match=True)
        self.assertIsNone(report["swap_rate"])
        self.assertEqual(sum(report["nearby_errors"].values()), 0)


class PairedTests(unittest.TestCase):
    def test_every_transition_including_unchanged_misses(self):
        points = [[450, 0], [451, 0], [np.nan, 0]]
        before = np.repeat([points], 3, axis=0)
        after = before.transpose(1, 0, 2)
        target = np.zeros_like(before)
        mask = np.ones((3, 3), bool)
        report = paired_score(before, after, target, mask)
        self.assertEqual(report["eligible"], 9)
        self.assertEqual(report["gained"], 2)
        self.assertEqual(report["lost"], 2)
        self.assertEqual(report["coverage_change"], 0)
        for row in report["transitions"].values():
            self.assertEqual(row, dict(correct=1, misplaced=1, missing=1))
        json.dumps(report, allow_nan=False)

    def test_same_mask_for_both_runs_and_custom_radius(self):
        target = np.zeros((1, 4, 2))
        before = [[[500, 0], [0, 0], [np.nan, np.nan], [0, 0]]]
        after = [[[0, 0], [np.nan, np.nan], [100, 0], [999, 0]]]
        mask = [[True, True, True, False]]
        report = paired_score(before, after, target, mask, radius=100)
        self.assertEqual(report["eligible"], 3)
        self.assertEqual(report["transitions"]["missing"]["correct"], 1)
        self.assertEqual(report["transitions"]["correct"]["missing"], 1)
        self.assertEqual(report["transitions"]["correct"]["misplaced"], 0)
        self.assertEqual(report["coverage_change"], 1 / 3)
        for key, xy in [("baseline_correct", before), ("candidate_correct", after)]:
            self.assertEqual(report[key], score(xy, target, mask, 100)["correct"])

    def test_misaligned_arrays_or_empty_mask(self):
        target = np.zeros((2, 1, 2))
        with self.assertRaises(ValueError):
            paired_score(target, target[:1], target, [[True], [True]])
        with self.assertRaises(ValueError):
            paired_score(target, target, target, [[False], [False]])


class GroupTests(unittest.TestCase):
    def test_counts_ticks_once_and_separates_group_sizes(self):
        target = np.zeros((5, 3, 2))
        xy = target.copy()
        xy[0, 0] = [450, 0]
        xy[1, 1] = [451, 0]
        xy[2, 2] = np.nan
        xy[3, 1:] = np.nan
        xy[4] = np.nan
        eligible = [[1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 0, 0], [0, 0, 0]]
        result = group_score(xy, target, eligible)
        self.assertEqual(result["ticks"], 4)
        self.assertEqual(result["all_returned"], 3)
        self.assertEqual(result["all_correct"], 2)
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(score(xy, target, eligible)["coverage"], 6 / 8)
        self.assertEqual(
            result["by_size"],
            [
                dict(size=1, ticks=1, all_returned=1, all_correct=1, coverage=1.0),
                dict(size=2, ticks=2, all_returned=2, all_correct=1, coverage=0.5),
                dict(size=3, ticks=1, all_returned=0, all_correct=0, coverage=0.0),
            ],
        )
        json.dumps(result, allow_nan=False)

    def test_all_missing_and_empty_masks_are_different(self):
        target = np.zeros((2, 2, 2))
        xy = np.full_like(target, np.nan)
        result = group_score(xy, target, [[True, True], [True, False]])
        self.assertEqual((result["ticks"], result["all_returned"], result["coverage"]), (2, 0, 0))
        with self.assertRaisesRegex(ValueError, "No eligible samples"):
            group_score(xy, target, np.zeros((2, 2), bool))

    def test_every_player_must_match_their_own_reference(self):
        target = np.array([[[0, 0], [900, 0]]])
        xy = target[:, ::-1]
        self.assertEqual(group_score(xy, target, [[True, True]])["all_correct"], 0)
        self.assertEqual(group_score(xy, target, [[True, True]], radius=900)["all_correct"], 1)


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


class TeamProximityTests(unittest.TestCase):
    def test_partition_is_exclusive_and_counts_players_once(self):
        # A non-roster order and an eligible subset with bystanders on both sides.
        target = np.tile([[0, 0], [1800, 0], [1200, 0], [1900, 0]], (6, 1, 1))
        xy = target.astype(float)
        xy[:, 0, 0] = [1200, 1900, 1500, 3000, np.nan, 450]
        eligible = np.tile([True, False, False, False], (6, 1))
        alive = np.ones_like(eligible)
        teams = ["red", "blue", "red", "blue"]
        report = score(xy, target, eligible, alive=alive, teams=teams)
        self.assertEqual(
            report.pop("error_proximity"),
            dict(teammate_only=1, opponent_only=1, both=1, neither=1),
        )
        self.assertEqual(report, score(xy, target, eligible, alive=alive))
        self.assertEqual(report["swap_rate"], 3 / 5)
        self.assertEqual(report["coverage"], 1 / 6)

    def test_excludes_dead_and_correct_even_at_custom_radius(self):
        target = [[[0, 0], [300, 0], [400, 0]]]
        xy = [[[300, 0], [300, 0], [400, 0]]]
        eligible = [[True, True, False]]
        result = score(xy, target, eligible, radius=100, teams=["red", "blue", "red"])
        self.assertEqual(
            result["error_proximity"],
            dict(teammate_only=0, opponent_only=1, both=0, neither=0),
        )
        json.dumps(result, allow_nan=False)

    def test_requires_one_export_team_per_champion(self):
        xy = np.zeros((1, 2, 2))
        for bad in (["blue"], [["red", "blue"]], ["red", "unknown"], [None, "red"]):
            with self.subTest(teams=bad), self.assertRaisesRegex(ValueError, "teams"):
                score(xy, xy, [[True, True]], teams=bad)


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
        self.assertAlmostEqual(report["log_loss"], -(np.log(0.8) + np.log(0.4)) / 2)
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

    def test_log_loss_handles_certainty_and_tiny_probabilities(self):
        for p, expected in (
            ([1, 0], 0),
            ([0, 1], -np.log(1e-12)),
            ([1e-20, 1], -np.log(1e-12)),
            ([0.5, 0.5], np.log(2)),
        ):
            with self.subTest(p=p), np.errstate(divide="raise", invalid="raise"):
                report = calibration(self.xy, self.target, self.mask, [[*p, np.nan, np.nan]])
                self.assertAlmostEqual(report["log_loss"], expected)
                json.dumps(report, allow_nan=False)

    def test_no_returns(self):
        self.xy.fill(np.nan)
        report = calibration(self.xy, self.target, self.mask, np.zeros_like(self.p))
        self.assertEqual(report["coverage"], 0)
        for key in ("mean_confidence", "returned_accuracy", "brier", "log_loss", "ece"):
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
