import json
import unittest

import numpy as np

from rifttrace.metrics import (
    departure_score,
    departure_time_score,
    movement_score,
    paired_departure_interval,
    trace_score,
)


def path(*xs):
    return [[x, 500] for x in xs]


class TraceTests(unittest.TestCase):
    def test_route_and_events_must_pass_together(self):
        truth = [path(0, 450, 900), path(0, 600, 0), path(0, 100, 200)]
        pred = [path(0, 449, 900), path(0, 1100, 0), path(0, 100, 200)]
        report = trace_score(pred, truth, [1, 1, 1], confidence=[0.2, 0.4, 0.9])
        self.assertEqual(report["route_correct"], 2)
        self.assertEqual(report["timing_correct"], 2)
        self.assertEqual(report["correct"], 1)
        self.assertEqual(report["coverage"], 1 / 3)
        self.assertAlmostEqual(report["mean_confidence"], 0.5)
        self.assertAlmostEqual(report["returned_log_loss"], -np.log(0.8 * 0.6 * 0.9) / 3)
        json.dumps(report, allow_nan=False)

    def test_arrival_requires_exact_step_and_cell(self):
        truth = [path(1000, 2973, 2973, 2973), path(1400, 1487, 1500, 1600)]
        pred = [path(1000, 2974, 2974, 2974), path(1400, 1400, 1500, 1600)]
        report = trace_score(pred, truth, [1, 1])
        self.assertEqual(report["route_correct"], 2)
        self.assertEqual(report["timing_correct"], 0)
        self.assertEqual(report["correct"], 0)

    def test_correct_absence_does_not_require_same_start_cell(self):
        pred = [path(1487, 1487, 1487)]
        truth = [path(1037, 1037, 1037)]
        self.assertEqual(trace_score(pred, truth, [1])["correct"], 1)
        self.assertEqual(trace_score([path(1400, 1487, 1487)], truth, [1])["correct"], 0)

    def test_gaps_stay_in_denominator_and_exclusions_do_not(self):
        truth = np.array([path(0, 0, 0), path(0, 0, 0), path(0, 0, np.nan)])
        pred = truth.copy()
        pred[0, 1] = np.nan
        report = trace_score(pred, truth, [1, 1, 0], confidence=[np.nan, 0.5, np.nan])
        self.assertEqual(report["eligible"], 2)
        self.assertEqual(report["returned"], 1)
        self.assertEqual(report["coverage"], 0.5)
        self.assertEqual(report["returned_accuracy"], 1)
        self.assertEqual(report["timing_correct"], 1)
        self.assertAlmostEqual(report["returned_log_loss"], np.log(2))
        self.assertTrue(np.isnan(pred[0, 1]).all())
        empty = trace_score(pred, truth, [1, 0, 0], confidence=[np.nan] * 3)
        self.assertEqual(empty["coverage"], 0)
        self.assertIsNone(empty["returned_accuracy"])
        self.assertIsNone(empty["mean_confidence"])
        self.assertIsNone(empty["returned_log_loss"])

    def test_rejects_incomplete_truth_and_invalid_returned_probabilities(self):
        q = [path(0, 450, 0)]
        for p in ([np.nan], [1.2], [-1], [True], ["0.5"], [[0.5]], []):
            with self.subTest(p=p), self.assertRaises(ValueError):
                trace_score(q, q, [1], confidence=p)
        for ref in ([path(0, np.nan, 0)], [path(0, 14871, 0)], [path(0, 0)]):
            with self.assertRaises(ValueError):
                trace_score(ref, ref, [1])
        with self.assertRaises(ValueError):
            trace_score(q, q, [False])


class DepartureTimeTests(unittest.TestCase):
    def test_first_crossing_counts_even_after_return(self):
        routes = [path(500, 50, 500), path(0, 449, 450), path(0, 449, 0)]
        p = [[0.1, 0.8, 0.1], [0.1, 0.6, 0.3], [0.5, 0.5, 0]]
        report = departure_time_score(p, routes, [1, 1, 1])
        self.assertEqual(report["events"], 2)
        self.assertEqual(report["correct_departures"], 1)
        self.assertEqual(report["correct_absences"], 1)
        self.assertEqual(report["accuracy"], 2 / 3)
        self.assertAlmostEqual(report["log_loss"], -np.log(0.8 * 0.3 * 0.5) / 3)
        json.dumps(report, allow_nan=False)

    def test_missing_start_or_future_is_never_imputed(self):
        for route in [path(np.nan, 450), path(0, np.nan), path(0, 14871), path(0)]:
            with self.subTest(route=route), self.assertRaises(ValueError):
                departure_time_score([[0, 1]], [route], [True])

    def test_fallback_only_affects_full_loss(self):
        routes = [path(0, 450), path(100, 100), path(0, np.nan)]
        p = [[0.25, 0.75], [np.nan, np.nan], [0, np.inf]]
        report = departure_time_score(p, routes, [1, 1, 0], fallback=[1, 0])
        self.assertEqual((report["eligible"], report["returned"], report["correct"]), (2, 1, 1))
        self.assertEqual(report["correct_absences"], 0)
        self.assertAlmostEqual(report["returned_log_loss"], -np.log(0.75))
        self.assertAlmostEqual(report["log_loss"], -np.log(0.75) / 2)
        missing = departure_time_score(p, routes, [0, 1, 0])
        self.assertIsNone(missing["returned_log_loss"])
        self.assertAlmostEqual(missing["log_loss"], np.log(2))

    def test_exact_ties_and_zero_probability(self):
        p = [[0, 0.5, 0.5], [0, 0, 1]]
        report = departure_time_score(p, [path(0, 450, 900), path(0, 1, 2)], [1, 1])
        self.assertEqual(report["correct"], 1)
        self.assertAlmostEqual(report["log_loss"], -np.log(0.5e-12) / 2)

    def test_reject_partial_or_invalid_distributions(self):
        for row in [[0, np.nan], [1], [1, 1], [-1, 2], [0, np.inf], [False, True]]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                departure_time_score([row], [path(0, 0)], [True])
            with self.assertRaises(ValueError):
                departure_time_score([[1, 0]], [path(0, 0)], [True], fallback=row)


class PairedDepartureTests(unittest.TestCase):
    def test_changed_availability_and_brief_exit_match_individual_scores(self):
        paths = [path(0, 450, 0), path(0, 0, 0), path(0, 0, 450), path(0, np.nan, 0)]
        old = [0.25, np.nan, 0.75, 3]
        new = [0.5, 0.1, np.nan, 4]
        mask = [1, 1, 1, 0]
        stats = paired_departure_interval(old, new, paths, mask, [4, 4, 7, 7], fallback=0.2)
        before, after = [departure_score(p, paths, mask, fallback=0.2) for p in [old, new]]
        self.assertEqual((stats["eligible"], stats["shared"]), (3, 1))
        self.assertEqual((stats["baseline_returned"], stats["candidate_returned"]), (2, 2))
        self.assertEqual(stats["accuracy"]["change"], 1 / 3)
        self.assertEqual((stats["accuracy"]["lower"], stats["accuracy"]["upper"]), (-1, 1))
        self.assertAlmostEqual(stats["log_loss"]["change"], after["log_loss"] - before["log_loss"])
        self.assertAlmostEqual(stats["shared_log_loss"]["change"], -np.log(2))
        self.assertIsNone(stats["shared_log_loss"]["lower"])
        json.dumps(stats, allow_nan=False)

    def test_no_shared_calls_and_asymmetric_missingness(self):
        args = ([np.nan, np.nan], [1, 0], [path(1, 451), path(2, 2)], [1, 1], [0, 1])
        stats = paired_departure_interval(*args)
        self.assertEqual(stats["accuracy"]["change"], 1)
        self.assertEqual(stats["log_loss"]["valid_draws"], 5000)
        self.assertAlmostEqual(stats["log_loss"]["upper"], -np.log(2))
        self.assertIsNone(stats["shared_log_loss"]["change"])
        self.assertEqual(stats["shared_log_loss"]["contributing_blocks"], 0)
        self.assertEqual(stats["accuracy"], paired_departure_interval(*args, fallback=0)["accuracy"])

    def test_check_both_probabilities_and_one_block_per_route(self):
        tail = ([path(0, 450)], [1])
        for a, b, blocks in [([1.2], [0], [1]), ([1], [-1], [2]), ([1], [0], [1, 2]),
                             ([0], [1], [0.1]), ([1], [], [0])]:
            with self.subTest(a=a, b=b, blocks=blocks), self.assertRaises(ValueError):
                paired_departure_interval(a, b, *tail, blocks)


class DepartureTests(unittest.TestCase):
    def test_reliability_compares_probabilities_with_event_rates(self):
        routes = [path(0, 450, 0), path(0, 0, 0)] * 3
        p = [0.2, 0.25, 0.8, 0.8, np.nan, 1.0]
        mask = [1, 1, 1, 1, 1, 0]
        report = departure_score(p, routes, mask, reliability=True, by_class=True)
        stats = report.pop("reliability")
        self.assertEqual(report, departure_score(p, routes, mask, by_class=True))
        self.assertEqual(stats["event_rate"], 0.5)
        self.assertAlmostEqual(stats["mean_probability"], 2.05 / 4)
        self.assertAlmostEqual(stats["brier"], (0.8**2 + 0.25**2 + 0.2**2 + 0.8**2) / 4)
        self.assertAlmostEqual(stats["ece"], (0.275 + 0.3) / 2)
        self.assertEqual(stats["bins"][2]["count"], 2)
        self.assertEqual(stats["bins"][2]["event_rate"], 0.5)
        self.assertAlmostEqual(stats["bins"][2]["mean_probability"], 0.225)
        self.assertIsNone(stats["bins"][3]["event_rate"])
        other = departure_score(p, routes, mask, fallback=0.9, reliability=True, ranking=True)
        self.assertEqual(stats, other["reliability"])
        json.dumps(other, allow_nan=False)

    def test_reliability_keeps_export_precision_and_both_endpoints(self):
        p = np.array([0, 0.9, 1], dtype=np.float32)
        stats = departure_score(p, [path(0, 450)] * 3, [1] * 3, reliability=True)["reliability"]
        self.assertEqual(stats["bins"][0]["count"], 1)
        self.assertEqual(stats["bins"][9]["count"], 2)
        self.assertEqual(stats["bins"][9]["event_rate"], 1)
        self.assertAlmostEqual(stats["ece"], 1.1 / 3)

    def test_missing_calls_have_no_reliability_estimate(self):
        report = departure_score([np.nan], [path(0, 450)], [1], reliability=True)
        stats = report["reliability"]
        self.assertEqual(report["correct"], 0)
        for key in ("brier", "ece", "mean_probability", "event_rate"):
            self.assertIsNone(stats[key])
        self.assertEqual([b["count"] for b in stats["bins"]], [0] * 10)
        json.dumps(report, allow_nan=False)

    def test_ranking_groups_ties_and_leaves_misses_in_the_full_score(self):
        routes = [path(0, 450, 0), path(0, 0, 0)] * 3
        p = [0.9, 0.6, 0.6, 0.2, np.nan, 1.0]
        mask = [1, 1, 1, 1, 1, 0]
        report = departure_score(p, routes, mask, ranking=True, by_class=True)
        ranked = report.pop("ranking")
        self.assertEqual(report, departure_score(p, routes, mask, by_class=True))
        self.assertEqual((report["eligible"], report["returned"], report["events"]), (5, 4, 3))
        self.assertEqual((ranked["departures"], ranked["stays"]), (2, 2))
        self.assertEqual(ranked["prevalence"], 0.5)
        # Of four positive-negative pairs, three are in order and one ties.
        self.assertEqual(ranked["roc_auc"], 3.5 / 4)
        self.assertAlmostEqual(ranked["average_precision"], (1 + 2 / 3) / 2)
        routes[1], routes[2] = routes[2], routes[1]
        other = departure_score(p, routes, mask, fallback=0.99, ranking=True)
        self.assertEqual(other["ranking"], ranked)

    def test_constant_departure_scores_have_no_ranking_advantage(self):
        routes = [path(0, 450), path(0, 300), path(0, 0)]
        report = departure_score([0.1] * 3, routes, [1] * 3, ranking=True)
        self.assertEqual(report["ranking"]["roc_auc"], 0.5)
        self.assertAlmostEqual(report["ranking"]["average_precision"], 1 / 3)
        self.assertEqual(report["correct_departures"], 0)

    def test_ranking_requires_both_classes_among_returns(self):
        routes = [path(0, 450), path(0, 300)]
        for p, rate in (([np.nan, np.nan], None), ([0.8, np.nan], 1), ([np.nan, 0.2], 0)):
            with self.subTest(p=p):
                report = departure_score(p, routes, [1, 1], ranking=True)
                json.dumps(report, allow_nan=False)
                self.assertEqual(report["ranking"]["prevalence"], rate)
                self.assertIsNone(report["ranking"]["average_precision"])
                self.assertIsNone(report["ranking"]["roc_auc"])

    def test_always_predicting_departure_can_hide_missed_stays(self):
        routes = [path(0, 450, 0)] * 9 + [path(0, 449, 0)]
        p, mask = [0.9] * 10, [True] * 10
        report = departure_score(p, routes, mask, by_class=True)
        self.assertEqual(report["accuracy"], 0.9)
        self.assertEqual(report.pop("balanced_accuracy"), 0.5)
        classes = report.pop("by_class")
        self.assertEqual(classes["departure"]["recall"], 1)
        self.assertEqual(classes["stay"]["recall"], 0)
        self.assertAlmostEqual(classes["stay"]["log_loss"], -np.log(0.1))
        self.assertEqual(report, departure_score(p, routes, mask))

    def test_class_breakdown_counts_misses_against_the_actual_class(self):
        routes = [path(0, 500), path(0, 500), path(0, 100), path(0, 200)]
        report = departure_score(
            [0.5, np.nan, np.nan, 0.1], routes, [1, 1, 1, 0], fallback=0.8, by_class=True
        )
        move = report["by_class"]["departure"]
        stay = report["by_class"]["stay"]
        self.assertEqual((move["eligible"], move["returned"], move["correct"]), (2, 1, 1))
        self.assertEqual((stay["eligible"], stay["returned"], stay["correct"]), (1, 0, 0))
        self.assertAlmostEqual(move["log_loss"], -np.log(0.5 * 0.8) / 2)
        self.assertAlmostEqual(move["returned_log_loss"], -np.log(0.5))
        self.assertAlmostEqual(stay["log_loss"], -np.log(0.2))
        self.assertIsNone(stay["returned_log_loss"])
        self.assertEqual(report["balanced_accuracy"], 0.25)

    def test_balance_is_undefined_without_both_reference_classes(self):
        for end, absent in ((500, "stay"), (100, "departure")):
            report = departure_score([np.nan], [path(0, end)], [True], by_class=True)
            self.assertIsNone(report["balanced_accuracy"])
            missing = report["by_class"][absent]
            self.assertEqual(missing["eligible"], 0)
            self.assertIsNone(missing["recall"])
            self.assertIsNone(missing["log_loss"])
            json.dumps(report, allow_nan=False)

    def test_departure_includes_a_brief_exit_and_boundary(self):
        routes = [path(0, 450, 0), path(0, 449, 0), path(0, 200, 500)]
        report = departure_score([0.5, 0.9, 0.1], routes, [True] * 3)
        self.assertEqual(report["events"], 2)
        self.assertEqual(report["correct_departures"], 1)
        self.assertEqual(report["false_departures"], 1)
        self.assertEqual(report["correct_stays"], 0)
        self.assertEqual(report["accuracy"], 1 / 3)
        self.assertEqual(report["recall"], 0.5)
        self.assertAlmostEqual(report["log_loss"], -np.log(0.5 * 0.1 * 0.1) / 3)
        self.assertEqual(report["log_loss"], report["returned_log_loss"])

    def test_missing_forecasts_never_get_decision_credit(self):
        routes = [path(0, 500), path(0, 200), path(0, 500), path(0, 100), path(0, np.nan)]
        p = [0.8, 0.1, np.nan, np.nan, 1]
        r = departure_score(p, routes, [1, 1, 1, 1, 0], fallback=0.75)
        self.assertEqual((r["eligible"], r["returned"], r["correct"]), (4, 2, 2))
        self.assertEqual((r["correct_stays"], r["correct_departures"]), (1, 1))
        self.assertEqual(r["accuracy"], 0.5)
        self.assertEqual(r["recall"], 0.5)
        self.assertAlmostEqual(r["log_loss"], -np.log(0.8 * 0.9 * 0.75 * 0.25) / 4)
        self.assertAlmostEqual(r["returned_log_loss"], -np.log(0.8 * 0.9) / 2)
        self.assertTrue(np.isnan(p[2]))

    def test_no_calls_or_events_and_certain_errors(self):
        routes = [path(0, 200)]
        r = departure_score([np.nan], routes, [1])
        self.assertEqual(r["accuracy"], 0)
        self.assertIsNone(r["recall"])
        self.assertIsNone(r["returned_log_loss"])
        self.assertAlmostEqual(r["log_loss"], np.log(2))
        json.dumps(r, allow_nan=False)
        self.assertAlmostEqual(departure_score([1], routes, [1])["log_loss"], -np.log(1e-12))

    def test_invalid_probabilities_and_reference(self):
        good = [path(0, 450)]
        for bad in (-0.01, 1.01, np.inf, -np.inf, "0.4", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                departure_score([bad], good, [1])
            with self.assertRaises(ValueError):
                departure_score([0.5], good, [1], fallback=bad)
        for value in (np.nan, [0.2]):
            with self.assertRaises(ValueError):
                departure_score([0.5], good, [1], fallback=value)
        for routes in ([path(0)], [path(0, np.nan)], [path(-1, 0)], [path(0, 14871)]):
            with self.assertRaises(ValueError):
                departure_score([0.5], routes, [1])
        for p, mask in (([0.5], [0]), ([0.5], [np.nan]), ([[0.5]], [1]), ([0.5], [1, 0])):
            with self.assertRaises(ValueError):
                departure_score(p, good, mask)


class MovementTests(unittest.TestCase):
    def test_a_correct_departure_can_reach_the_wrong_cell(self):
        truth = [path(1000, 1450, 1500, 1600)]
        prediction = [path(1000, 1400, 3000, 3100)]
        report = movement_score(prediction, truth, [True])
        self.assertEqual(report["departure"]["correct"], 1)
        self.assertEqual(report["arrival"]["correct"], 0)
        self.assertEqual(report["arrival"]["calls"], 1)
        self.assertEqual(report["arrival"]["false_events"], 0)
        exact = movement_score(prediction, truth, [True], tolerance=0)
        self.assertEqual(exact["departure"]["correct"], 0)

    def test_brief_crossing_and_final_step_do_not_count_as_arrival(self):
        paths = [path(1000, 1500, 1000, 1500)]
        report = movement_score(paths, paths, [1])
        self.assertEqual(report["departure"]["events"], 1)
        self.assertEqual(report["arrival"]["events"], 0)
        self.assertIsNone(report["arrival"]["recall"])
        self.assertIsNone(report["arrival"]["precision"])

    def test_missing_path_is_neither_a_hit_nor_a_stationary_call(self):
        move = path(1000, 1600, 1600)
        stay = path(1000, 1000, 1000)
        predicted = np.array([move, move, move, stay, stay, move], float)
        predicted[1, -1] = np.nan
        report = movement_score(predicted, [move, move, stay, move, stay, move], [1, 1, 1, 1, 1, 0])
        self.assertEqual(report["eligible"], 5)
        self.assertEqual(report["all_returned"], 4)
        for name in ("departure", "arrival"):
            self.assertEqual(
                report[name],
                dict(
                    events=3,
                    calls=2,
                    correct=1,
                    false_events=1,
                    correct_absences=1,
                    precision=0.5,
                    recall=1 / 3,
                ),
            )

    def test_top_edge_and_last_cell_do_not_wrap_to_another_row(self):
        start = [14000, 14000]
        end = [14870, 14870]
        route = [[start, end, end]]
        self.assertEqual(movement_score(route, route, [True])["arrival"]["calls"], 0)

    def test_first_sustained_cell_and_its_entry_step(self):
        truth = [path(1400, 1487, 1500, 1600, 1600)]
        later = [path(1400, 1400, 1400, 1487, 1500)]
        self.assertEqual(movement_score(later, truth, [1])["arrival"]["correct"], 0)
        wide = movement_score(later, truth, [1], tolerance=2)
        self.assertEqual(wide["arrival"]["correct"], 1)
        self.assertEqual(wide["departure"]["events"], 0)
        self.assertEqual(wide["departure"]["false_events"], 0)

    def test_invalid_shapes_and_values(self):
        route = [path(0, 100, 200)]
        for tolerance in (-1, 0.1, True, [1]):
            with self.assertRaises(ValueError):
                movement_score(route, route, [1], tolerance=tolerance)
        for bad in ([path(1, 2)], [path(1, 2, 14871)], [path(1, -1, 2)]):
            with self.assertRaises(ValueError):
                movement_score(bad, bad, [1])
        with self.assertRaises(ValueError):
            movement_score(route, [path(1, np.nan, 2)], [1])
        with self.assertRaises(ValueError):
            movement_score(route, route, [False])
