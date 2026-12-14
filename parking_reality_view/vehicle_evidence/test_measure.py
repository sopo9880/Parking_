import itertools
import unittest

import numpy as np

from measure import identity, identity_rates, location, match, count_metrics, matched_rates


class Scoring(unittest.TestCase):
    def test_count_correct_but_all_positions_wrong(self):
        c, found, offsets = location([[75, 75, 95, 99]], [[1, 1, 12, 12]], [100, 100])
        self.assertEqual((c['exact'], c['joint'], c['count_only']), (1, 0, 1))
        self.assertEqual((found, offsets), (set(), []))
        self.assertEqual(matched_rates(c, offsets)['edge_recall'], 0.)

    def test_unplaced_counts_remain(self):
        c, _, _ = location([None], [[10, 8, 45, 50]], [100, 100], False)
        self.assertEqual((c['listed'], c['fp'], c['fn'], c['complete']), (1, 1, 1, 0))
        c, _, _ = location([], [], [100, 100], False)
        self.assertFalse(c['joint'])

    def test_cardinality_before_greedy(self):
        # First prediction matches either label. Second one matches the first only.
        a = [[1, 0, 11, 10], [-1, 0, 9, 10]]
        b = [[0, 0, 10, 10], [4, 0, 14, 10]]
        self.assertEqual(match(a, b), {0: 1, 1: 0})
        self.assertEqual(match([], b), {})
        self.assertEqual(match(a, []), {})

    def test_pair_vs_group_counts(self):
        c = identity([[(0, 0), (1, 0), (2, 0)]], [{0: 1}]*3, 1)
        self.assertEqual((c['consistent_pairs'], c['original_redundancy']), (3, 2))
        self.assertEqual(identity_rates(c)['recovered_pair_share'], 1)

    def test_every_small_identity_assignment(self):
        groups = [[(0, 0), (1, 0), (2, 0)], [(0, 1)]]
        for t in itertools.product([0, 1, 2, None], repeat=4):
            if t[0] is not None and t[0] == t[3]:
                continue
            links = [{}, {}, {}]
            for (i, j), obj in zip(groups[0]+groups[1], t):
                if obj is not None:
                    links[i][j] = obj
            c = identity(groups, links, 3)
            self.assertEqual(c['wrong_pairs']+c['consistent_pairs']+c['untested_pairs'], 3)
            self.assertEqual(c['available'], len(set(t)-{None}))
            self.assertEqual(c['duplicates_remaining']+c['unassigned_groups']-c['collapsed']-c['missed'], -1)

    def test_multiple_cancellations(self):
        c = identity([[(0, 0), (1, 0)], [(2, 0)], [(2, 1)]],
                     [{0: 0}, {0: 1}, {0: 0}], 3)
        self.assertEqual([c[x] for x in ('wrong_pairs', 'duplicates_remaining', 'unassigned_groups', 'missed')],
                         [1, 1, 1, 1])
        self.assertEqual((c['exact_count'], c['exact_supported']), (1, 0))

    def test_signed_cancellation(self):
        c = count_metrics([10, 20], [12, 18])
        self.assertEqual((c['mae'], c['bias'], c['exact'], c['rmse']), (2., 0., 0, 2.))


if __name__ == '__main__':
    unittest.main()
