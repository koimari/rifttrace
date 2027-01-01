import unittest

import numpy as np

from rifttrace.metrics import cluster_mask, group_score, score


class ClusterMaskTests(unittest.TestCase):
    def setUp(self):
        # Three players per team along a chain. A distant pair sits outside it.
        self.teams = ["blue", "red"] * 4
        self.reference = np.zeros((2, 8, 2))
        self.reference[:, :, 0] = [0, 2000, 4000, 6000, 8000, 10000, 13000, 13100]
        self.alive = np.ones((2, 8), dtype=bool)

    def test_chained_neighbors_and_disconnected_pair(self):
        result = cluster_mask(self.reference, self.alive, self.teams)
        self.assertEqual(result.dtype, np.bool_)
        np.testing.assert_array_equal(result, [[True] * 6 + [False] * 2] * 2)
        self.assertFalse(
            cluster_mask(self.reference, self.alive, self.teams, max_distance=1999).any()
        )

    def test_dead_player_cannot_join_two_groups(self):
        self.alive[1, 2] = False
        result = cluster_mask(self.reference, self.alive, self.teams)
        self.assertEqual(result[0].sum(), 6)
        self.assertFalse(result[1].any())
        self.reference[1, 2] = np.nan
        np.testing.assert_array_equal(cluster_mask(self.reference, self.alive, self.teams), result)

    def test_counts_each_team_within_each_group(self):
        # Six living players together, but only two of them are red.
        teams = ["blue"] * 4 + ["red"] * 4
        self.assertFalse(cluster_mask(self.reference, self.alive, teams).any())
        result = cluster_mask(self.reference, self.alive, teams, min_per_team=2)
        self.assertEqual(result.sum(), 12)

    def test_each_qualifying_group_counts_at_the_same_tick(self):
        result = cluster_mask(self.reference, self.alive, self.teams, min_per_team=1)
        self.assertTrue(result.all())
        predicted = self.reference.copy()
        predicted[0, 6] = np.nan
        self.assertEqual(score(predicted, self.reference, result)["correct"], 15)
        report = group_score(predicted, self.reference, result)
        self.assertEqual((report["all_correct"], report["ticks"]), (1, 2))

    def test_agrees_with_independent_search_after_reordering(self):
        rng = np.random.default_rng(8)
        teams = np.array(["blue", "red"] * 5)
        xy = rng.uniform(0, 6000, (60, 10, 2))
        alive = rng.random((60, 10)) < 0.85
        expected = np.zeros_like(alive)
        for tick, points in enumerate(xy):
            left = set(np.flatnonzero(alive[tick]))
            while left:
                queue = [left.pop()]
                for player in queue:
                    neighbors = {
                        i for i in left if np.linalg.norm(points[i] - points[player]) <= 2000
                    }
                    queue.extend(neighbors)
                    left -= neighbors
                if all((teams[queue] == team).sum() >= 3 for team in ("blue", "red")):
                    expected[tick, queue] = True
        self.assertTrue(expected.any())
        order = rng.permutation(10)
        actual = cluster_mask(xy[:, order], alive[:, order], teams[order])
        np.testing.assert_array_equal(actual, expected[:, order])

    def test_invalid_inputs(self):
        for keyword, bad in (
            ("max_distance", [np.inf, np.nan, -1, True, "5", [1]]),
            ("min_per_team", [0, -1, 1.5, True, "3", [2]]),
        ):
            for value in bad:
                with self.subTest(keyword=keyword, value=value), self.assertRaises(ValueError):
                    cluster_mask(self.reference, self.alive, self.teams, **{keyword: value})
        for teams in (self.teams[:-1], ["green"] * 8):
            with self.assertRaises(ValueError):
                cluster_mask(self.reference, self.alive, teams)
        with self.assertRaises(ValueError):
            cluster_mask(self.reference, np.full((2, 8), np.nan), self.teams)
        with self.assertRaises(ValueError):
            cluster_mask(self.reference, self.alive[0], self.teams)
        self.reference[0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            cluster_mask(self.reference, self.alive, self.teams)
