import itertools
import unittest

import numpy as np
from preserve import competes, displayed, group_candidates, matrix, proposals, selected

L = [(0, 60, 60, 100), (24, 76, 52, 100), (46, 100, 54, 100)]


def box(x, c=.71, w=8, y=10):
    return [x, y, x+w, y+10, c, 2]


def one(parts, base=()):
    return proposals((100, 100), base, parts, L)


class PreserveTests(unittest.TestCase):
    def test_one_vote_does_not_create_two(self):
        r = one([[box(27)], [], []])
        self.assertEqual((r['methods']['B'], r['methods']['C'], r['methods']['D']), ([0], [], []))

    def test_full_and_cropped_identical(self):
        r = one([[box(27)], [box(3)], []], [box(27)])
        self.assertFalse(r['additions'])
        self.assertEqual(r['audit']['overlaps_original'], 2)

    def test_new_with_two_supports(self):
        r = one([[box(27, .9)], [box(3, .85)], [box(38, .93)]])
        self.assertEqual(selected(r,'C').tolist(), [box(27, .9)])
        self.assertEqual(selected(r,'D').tolist(), [box(84, .93)])
        self.assertEqual(len(selected(r,'B')), 2)

    def test_seam_rejects_original_edge_allowed(self):
        r = one([[box(0), box(51)], [box(1)], [box(46)]])
        self.assertEqual(r['audit']['at_cut'], 2)
        self.assertEqual({b[0] for b in selected(r,'B')}, {0, 92})

    def test_three_way(self):
        r = one([[box(49)], [box(25)], [box(3)]])
        self.assertEqual(len(r['additions']), 1)
        self.assertEqual(len(r['additions'][0]['voters']), 3)

    def test_fragment_much_smaller(self):
        primary = np.array([[5, 5, 95, 95, .4, 2]])
        r = one([[box(27)], [box(3)], []], primary)
        self.assertFalse(r['additions'])
        self.assertTrue(np.array_equal(displayed(primary, r, 'B'), primary))

    def test_no_same_input_merge(self):
        r = one([[box(26), box(27)], [box(3)], []])
        self.assertFalse(r['additions'])
        self.assertEqual(r['audit']['competing_observations'], 3)

    def test_no_chain(self):
        g, hold = group_candidates(matrix([box(20),box(22),box(24)]), [(0,0),(1,0),(2,0)])
        self.assertFalse(g)
        self.assertEqual(sorted(hold), [0,1,2])

    def test_invalid_input(self):
        self.assertRaises(ValueError, one, [[box(60)], [], []])
        self.assertRaises(ValueError, matrix, [box(1, 1.001)])

    def test_empty(self):
        r = one([[], [], []])
        self.assertEqual(displayed([], r, 'C').shape, (0,6))

    def test_preservation_and_budget(self):
        rng = np.random.default_rng(93)
        for _ in range(150):
            base = [box(rng.integers(0, 90), y=rng.integers(0, 90)) for i in range(4)]
            raw = [[box(int(rng.integers(0, width-8)), float(rng.random()),
                        y=int(rng.integers(0, 90))) for n in range(rng.integers(0, 12))]
                   for _, _, width, _ in L]
            r = one(raw, base)
            b = selected(r, 'B')
            self.assertEqual(len(selected(r, 'C')), len(selected(r, 'D')))
            for m in 'ABCD':
                np.testing.assert_array_equal(displayed(base, r, m)[:4], base)
            self.assertFalse(competes(b,matrix(base)).any())
            self.assertEqual(competes(b, b).sum(), len(b))
            for i in r['methods']['C']:
                voters = r['additions'][i]['voters']
                self.assertTrue(len(voters) >= 2)
                self.assertEqual(len(voters),len({v[0] for v in voters}))

    def test_sensor_order_irrelevant(self):
        pieces = [[box(27, .9)], [box(3,.86)], [box(40,.67)]]
        for order in itertools.permutations(range(3)):
            r = proposals((100,100), [], [pieces[i] for i in order],[L[i] for i in order])
            self.assertEqual(selected(r,'C').tolist(), [box(27, .9)])


if __name__ == '__main__':
    unittest.main()
