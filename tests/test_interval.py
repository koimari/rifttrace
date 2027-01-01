import unittest

import numpy as np

from rifttrace.metrics import paired_interval, paired_score


class PairedIntervalTests(unittest.TestCase):
    def setUp(self):
        self.reference = np.zeros((4, 2, 2))
        self.before = self.reference.copy()
        self.after = self.reference.copy()
        self.before[:2] = np.nan
        self.after[2:] = 500
        self.mask = np.ones((4, 2), dtype=bool)
        self.mask[2:, 1] = False
        self.args = self.before, self.after, self.reference, self.mask

    def test_whole_blocks_and_unequal_denominators(self):
        # One block gains all four positions. The other loses both.
        r = paired_interval(*self.args, [10, 10, 20, 20])
        self.assertEqual(r["coverage_change"], paired_score(*self.args)["coverage_change"])
        self.assertAlmostEqual(r["coverage_change"], 2 / 6)
        self.assertEqual((r["lower"], r["upper"]), (-1.0, 1.0))
        self.assertEqual(r["valid_draws"], 5000)
        self.assertEqual(r["contributing_blocks"], 2)

    def test_repeated_nonadjacent_blocks_stay_together(self):
        r = paired_interval(*self.args, [0, 1, 0, 1])
        self.assertEqual(r["lower"], r["upper"])
        self.assertEqual(r["lower"], 1 / 3)

    def test_no_estimate_from_one_eligible_block(self):
        self.mask[2:] = False
        r = paired_interval(*self.args, [0, 0, 1, 2])
        self.assertEqual((r["blocks"], r["contributing_blocks"]), (3, 1))
        self.assertIsNone(r["lower"])
        self.assertIsNone(r["upper"])
        self.assertEqual(r["valid_draws"], 0)
        self.assertEqual(r["coverage_change"], 1)

    def test_empty_draws_are_counted_separately(self):
        self.mask[2:] = False
        r = paired_interval(*self.args, range(4), seed=17)
        self.assertEqual(r, paired_interval(*self.args, range(4), seed=17))
        self.assertLess(r["valid_draws"], 5000)
        self.assertGreater(r["valid_draws"], 0)
        self.assertEqual((r["lower"], r["upper"]), (1.0, 1.0))

    def test_radius_and_missing_coordinates(self):
        self.after[2:] = [500, 0]
        r = paired_interval(*self.args, [0, 0, 1, 1], radius=500)
        self.assertEqual(r["coverage_change"], 4 / 6)
        self.assertEqual((r["lower"], r["upper"]), (0.0, 1.0))

    def test_reject_invalid_block_ids(self):
        for ids in ([1], [[0], [1], [2], [3]], [0, 0, 1, np.nan], [False] * 4):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                paired_interval(*self.args, ids)
