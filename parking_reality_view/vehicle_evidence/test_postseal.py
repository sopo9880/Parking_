"""Scoring unit tests using artificial coordinate arrays only."""
import unittest

import numpy as np
from annotations import Truth, exposed_polygons
from audit import cardinality
from measure import match

FRAME = [(0, 60, 120, 200), (24, 76, 52, 100), (46, 100, 54, 100)]


class PostSealTests(unittest.TestCase):
    def test_cut_returns_actual_visible_geometry_not_whole_rectangle(self):
        obj = [{'segmentation': [[4, 3, 10, 3, 10, 29, 4, 29], [80, 40, 85, 40, 85, 60, 80, 60]]}]
        left, middle, right = exposed_polygons(obj, FRAME, 100, 100)
        self.assertFalse(middle)
        np.testing.assert_allclose(left[0][1], [8, 6, 22, 60])
        np.testing.assert_allclose(right[0][1], [34, 40, 40, 61])
        self.assertEqual(left[0][0], right[0][0])

    def test_empty_truth_is_scored(self):
        truth = Truth(0, [])
        self.assertTrue(truth.has_instances)
        self.assertEqual(truth.boxes, [])
        self.assertFalse(Truth(0, None).has_instances)

    def test_all_three_views_reuse_one_instance(self):
        truth = Truth(1, [{'bbox': [50, 32, 5, 10],
                           'segmentation': [[50, 32, 54, 32, 54, 41, 50, 41]]}])
        rec = dict(references={'native': {'size': [100, 100]}},
                   cameras=[dict(coords=[x]) for x in
                            ([100, 64, 110, 84], [26, 32, 31, 42], [4, 32, 9, 42])])
        self.assertEqual(truth.assignments(rec, FRAME), [{0: 0}]*3)

    def test_distinct_maximum_cardinality(self):
        rng = np.random.default_rng(932)
        for _ in range(300):
            a, b = (rng.integers(0, 20, size=(n, 4)) for n in rng.integers(0, 17, size=2))
            for x in (a, b):
                x[:, 2:] += x[:, :2]+5
            self.assertEqual(len(match(a, b)), cardinality(a, b))


if __name__ == '__main__':
    unittest.main()
