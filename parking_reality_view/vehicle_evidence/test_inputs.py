"""No source images, labels, model or network required."""
import unittest

import cv2 as cv
import numpy as np

from fuse import combine, partition, visible
from inputs import panels
from registration import anchors, bounds, fit, maps, project, register


def reg(translations, valid=(True, True, True)):
    rows = []
    for enabled, (a, b) in zip(valid, [(0, 1), (0, 2), (1, 2)]):
        mat = [[1, 0, translations[b]-translations[a]], [0, 1, 0], [0, 0, 1]]
        rows.append(dict(pair=[a, b], matrix=mat, reason='pass' if enabled else 'fail'))
    return dict(pairs=rows, sizes=[(100, 80)]*3, cycle_ok=True)


class TestFusion(unittest.TestCase):
    def test_missing_edge_is_not_transitive(self):
        detections = [[[7, 3, 17, 24]]]*3
        result = combine(reg([0]*3, (True, False, True)), detections, 'fullbox')
        self.assertEqual(len(result['groups']), 3)
        self.assertEqual(len(result['ambiguous']), 3)
        self.assertTrue(result['map_complete'])

    def test_three_identical(self):
        x = [[[20, 25, 60, 70]]]*3
        for mode in ('common', 'fullbox'):
            result = combine(reg([1, 1, 1]), x, mode)
            self.assertEqual(result['positions'], [[20., 25., 60., 70.]])
            self.assertEqual(len(result['groups'][0]), 3)
        self.assertEqual(len(combine(reg([1, 1, 1]), x, 'sum3')['positions']), 3)

    def test_no_background(self):
        empty = np.zeros((200, 250, 3), np.uint8)
        r = register([empty]*3)
        self.assertFalse(maps(r))
        self.assertIsNone(anchors(r)[1])
        c = combine(r, [[], [[21, 20, 45, 80]], []], 'common')
        self.assertEqual(c['positions'], [None])
        self.assertFalse(c['map_complete'])

    def test_clipped(self):
        x = [[[60, 10, 100, 50]], [[0, 10, 55, 50]], []]
        r = reg([0, 85, 170], (True, False, True))
        self.assertEqual(len(combine(r, x, 'fullbox')['groups']), 2)
        self.assertEqual(combine(r, x, 'common')['positions'], [[60., 10., 140., 50.]])

    def test_tiny_sliver(self):
        x = [[[60, 10, 100, 50]], [[0, 10, 55, 50]], []]
        self.assertEqual(len(combine(reg([0, 99, 170]), x, 'common')['groups']), 2)
        self.assertEqual(visible(np.array([[1, 2, 3, 4]]), np.array([[1, 2, 3, 4]]),
                                 np.array([2, 2, 2, 4]))[0, 0], 0.)

    def test_conflict_keeps_all(self):
        group, pending = partition([2, 1, 0], {((0, 0), (1, 0)), ((0, 1), (1, 0))})
        self.assertEqual(len(pending), 3)
        self.assertEqual(len(group), 3)
        with self.assertRaises(ValueError):
            partition([2, 0, 0], {((0, 0), (0, 1))})

    def test_cycle_rejection(self):
        r = dict(reg([0, 0, 0]), cycle_ok=False)
        self.assertEqual(maps(r), {})

    def test_pair_order_and_indirect_coordinates(self):
        transform = anchors(reg([50, 0, -20], (False, True, True)))[1]
        np.testing.assert_allclose(bounds(transform, [[2, 4, 10, 20]]), [[-48, 4, -40, 20]])

    def test_partition_completeness_under_random_competition(self):
        rng = np.random.default_rng(2301)
        for _ in range(100):
            sizes = rng.integers(0, 6, 3)
            keys = [(v, i) for v, n in enumerate(sizes) for i in range(n)]
            edges = {(a, b) for a in keys for b in keys if a[0] < b[0] and rng.random() < .21}
            groups, _ = partition(sizes, edges)
            self.assertEqual(sorted(k for g in groups for k in g), keys)
            for g in groups:
                self.assertEqual(len(g), len({v for v, i in g}))
                self.assertTrue(all((a, b) in edges for a in g for b in g if a < b))


class TestRegistration(unittest.TestCase):
    def test_known_similarity(self):
        p = np.random.default_rng(5).uniform(0, 400, (180, 2))
        t = np.array([[1.2, 0, 35], [0, 1.2, -30], [0, 0, 1]])
        to = project(t, p)
        row = fit((0, 1), to, p)
        self.assertEqual(row['reason'], 'pass')
        np.testing.assert_allclose(t, row['matrix'], atol=.001)

    def test_rejects_conflicting_holdout(self):
        p = np.random.default_rng(45).uniform(0, 400, (180, 2))
        wrong = p.copy()
        wrong[(np.floor(p/48).sum(1) % 3) == 0] += 40
        self.assertEqual(fit((0, 1), p, wrong)['reason'], 'holdout')

    def test_repeated_single_line(self):
        p = np.array([[i, 0] for i in range(200)])
        self.assertNotEqual(fit((0, 1), p, p)['reason'], 'pass')

    def test_views_deterministic_and_noncircular(self):
        im = np.random.default_rng(1).integers(0, 256, (201, 501, 3), dtype=np.uint8)
        a, first = panels(im, 'a')
        b, second = panels(im, 'a')
        self.assertEqual(first, second)
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(a, b)))
        pieces = sorted(panels(im, 'b', separate=True)[1])
        self.assertEqual(pieces[0][0], 0)
        self.assertEqual(pieces[2][1], 501)
        self.assertTrue(all(x[1] == y[0] for x, y in zip(pieces, pieces[1:])))


if __name__ == '__main__':
    unittest.main()
