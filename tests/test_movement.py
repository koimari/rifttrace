import unittest

import numpy as np

from rifttrace.metrics import movement_score


def path(*xs):
    return [[x, 500] for x in xs]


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
