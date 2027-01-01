"""Route coverage must include abstentions and intermediate errors."""

import json
import unittest

import numpy as np

from rifttrace.metrics import route_score


class RouteTests(unittest.TestCase):
    def test_endpoint_can_be_right_after_a_wrong_turn_or_miss(self):
        target = np.zeros((4, 3, 2))
        predicted = target.copy()
        predicted[0, 0] = [270, 360]  # Exactly on the inclusive boundary.
        predicted[1, 1] = [451, 0]
        predicted[2, 1] = [0, np.nan]
        predicted[3, 2] = [np.nan, np.nan]
        report = route_score(predicted, target, [True] * 4)
        self.assertEqual(report["eligible"], 4)
        self.assertEqual(report["all_returned"], 2)
        self.assertEqual(report["all_correct"], 1)
        self.assertEqual(report["coverage"], 0.25)
        self.assertEqual([s["returned"] for s in report["by_step"]], [4, 3, 3])
        self.assertEqual([s["correct"] for s in report["by_step"]], [4, 2, 3])
        self.assertEqual([s["correct_through"] for s in report["by_step"]], [4, 2, 1])
        json.dumps(report, allow_nan=False)

    def test_whole_route_selection_and_custom_radius(self):
        reference = np.array([[[np.nan, np.nan]], [[100, 200]], [[100, 200]]])
        pred = np.zeros_like(reference)
        pred[1:] = [[[100, 201]], [[102, 200]]]
        report = route_score(pred, reference, [0, 1, 1], radius=1)
        self.assertEqual(report["eligible"], 2)
        self.assertEqual(report["all_returned"], 2)
        self.assertEqual(report["all_correct"], 1)
        self.assertEqual(len(report["by_step"]), 1)
        with self.assertRaises(ValueError):
            route_score(pred, reference, [1, 1, 1])

    def test_no_predictions(self):
        reference = np.zeros((2, 4, 2))
        report = route_score(np.full_like(reference, np.nan), reference, [True, True])
        self.assertEqual(report["eligible"], 2)
        self.assertEqual(report["all_returned"], 0)
        self.assertEqual(report["coverage"], 0.0)
        self.assertTrue(all(step["correct_through"] == 0 for step in report["by_step"]))

    def test_rejects_empty_and_misaligned_routes(self):
        xy = np.zeros((2, 3, 2))
        for mask in ([False, False], [True], [[True], [False]], [True, np.nan]):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                route_score(xy, xy, mask)
        for other in (xy[:, :2], xy[0], xy[..., 0], xy[:, :, :1]):
            with self.subTest(shape=other.shape), self.assertRaises(ValueError):
                route_score(other, xy, [True, True])
        with self.assertRaises(ValueError):
            route_score(xy[:, :0], xy[:, :0], [True, True])
        with self.assertRaises(ValueError):
            route_score(xy, xy, [True, True], radius=-1)
