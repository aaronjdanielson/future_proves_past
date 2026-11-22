"""D-067: cross-stopping splits the validation season's players into two fixed halves; the test season is untouched."""
import unittest

import numpy as np
import pandas as pd

from fpp.experiments.train import cross_stop_halves, cross_stop_parts, season_masks


def _old_halves(players):
    """The D-067 split exactly as written before the K-fold generalisation (2026-11-20)."""
    p = np.array(sorted(int(x) for x in players), dtype=np.int64)
    perm = np.random.default_rng(20260930).permutation(len(p))
    cut = (len(p) + 1) // 2
    return set(p[perm[:cut]].tolist()), set(p[perm[cut:]].tolist())


class CrossStopTests(unittest.TestCase):
    def test_two_parts_reproduce_the_d067_halves_exactly(self):
        for n in (1, 2, 7, 106, 107, 1749):
            players = list(range(5000, 5000 + n))
            self.assertEqual(cross_stop_parts(players, 2), _old_halves(players))
            self.assertEqual(cross_stop_halves(players), _old_halves(players))

    def test_five_parts_partition_balanced_and_fixed(self):
        players = list(range(100, 1849))
        parts = cross_stop_parts(players, 5)
        self.assertEqual(len(parts), 5)
        self.assertEqual(set().union(*parts), set(players))
        self.assertEqual(sum(len(p) for p in parts), len(players))         # disjoint
        sizes = [len(p) for p in parts]
        self.assertLessEqual(max(sizes) - min(sizes), 1)
        self.assertEqual(parts, cross_stop_parts(reversed(players), 5))   # input order does not matter

    def test_parts_need_two_or_more(self):
        with self.assertRaises(ValueError):
            cross_stop_parts([1, 2, 3], 1)

    def test_halves_are_balanced_complements_and_seed_independent(self):
        players = list(range(100, 207))
        a0, a1 = cross_stop_halves(players)
        b0, b1 = cross_stop_halves(reversed(players))             # input order does not matter
        self.assertEqual((a0, a1), (b0, b1))
        self.assertFalse(a0 & a1)
        self.assertEqual(a0 | a1, set(players))
        self.assertLessEqual(abs(len(a0) - len(a1)), 1)

    def test_masks(self):
        tu = pd.DataFrame({"player_id": [1, 1, 2, 3, 3], "season": [2020, 2021, 2021, 2019, 2021]})
        train, stop = season_masks(tu, train_max_season=2020, stop_season=2021)
        np.testing.assert_array_equal(train, [True, False, False, True, False])
        np.testing.assert_array_equal(stop, [False, True, True, False, True])
        train, stop = season_masks(tu, train_max_season=2020, stop_season=2021, stop_players={1, 3})
        np.testing.assert_array_equal(train, [True, False, True, True, False])      # player 2's validation season trains
        np.testing.assert_array_equal(stop, [False, True, False, False, True])
        self.assertFalse((train & stop).any())


if __name__ == "__main__":
    unittest.main()
