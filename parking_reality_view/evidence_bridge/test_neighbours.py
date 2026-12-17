"""Geometry and independent arithmetic controls; all inputs synthetic."""
import unittest
import numpy as np

from neighbours import send, guard
from audit_places import recount
from audit_times import events, overlap, cardinality


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0., 0.], [12., 0.], [1., 12.], [4., 3.], [20., 25.]])
        self.q = self.p @ np.array([[2., .5], [.25, 1.3]]) + [5., -4.]
        self.landmarks = [(k, k) for k in range(3)]
        self.base = {((1, k), (2, k)) for k in range(3)}
        self.new = {((1, 3), (2, 3))}

    def test_affine_and_reverse(self):
        self.assertEqual(send(self.p, self.q, 3, 3, self.landmarks), "keep")
        self.assertEqual(send(self.q, self.p, 3, 3, self.landmarks), "keep")
        expected = self.base | self.new
        kept, diag = guard({1: self.p, 2: self.q}, self.base, expected)
        self.assertEqual((kept, dict(diag)), (expected, {"keep": 1}))

    def test_no_extrapolation(self):
        self.assertEqual(send(self.p, self.q, 4, 4, self.landmarks), "outside")
        self.assertEqual(send(self.p, self.q, 3, 3, self.landmarks[:-1]), "few")

    def test_collinear_and_tied(self):
        flat = self.p.copy()
        flat[:, 1] = 1
        self.assertEqual(send(flat, self.q, 3, 3, self.landmarks), "outside")
        self.assertEqual(send(self.p, flat, 3, 3, self.landmarks), "outside")
        twins = np.vstack([self.q, self.q[3]])
        self.assertEqual(send(self.p, twins, 3, 3, self.landmarks), "mismatch")
        self.assertEqual(send(self.p, self.q, 3, 4, self.landmarks), "mismatch")

    def test_chain_reverts_together(self):
        trial = self.base | self.new | {((1, 3), (3, 3)), ((2, 3), (3, 3))}
        kept, reasons = guard({1: self.p, 2: self.q, 3: self.p}, self.base, trial)
        self.assertEqual(kept, self.base)
        self.assertEqual(dict(reasons), dict(component=1, few=2))
        with self.assertRaises(ValueError):
            guard({}, self.base, self.new)


class RecountTests(unittest.TestCase):
    def test_exact_count_can_hide_wrong_merger(self):
        u, v, w = (1, 2), (2, 4), (3, 0)
        _, z = recount([u, v, w], {(u, v)}, {u: 9, v: 6}, {6, 9})
        self.assertEqual(z["exact_count"], 1)
        self.assertEqual(z["joint"], 0)
        self.assertEqual(z["unknown_only"], 1)
        self.assertEqual(z["collapsed_different"], 1)

    def test_repeated_and_unscored(self):
        a, b, c = (1, 0), (2, 5), (3, 3)
        _, z = recount([a, b, c], {(a, b), (a, c), (b, c)}, {a: 7, b: 7}, {7})
        self.assertEqual(z["correct_collapse"], 1)
        self.assertEqual(z["unverified_collapse"], 1)
        self.assertEqual(z["joint"], 1)

    def test_direction_separate_from_magnitude(self):
        z = events([2, 4, 4, 3], [2, 3, 3, 4])
        self.assertEqual((z["sign"], z["exact_change"], z["reversed"]), (1, 0, 1))

    def test_inclusive_overlap_and_reassignment(self):
        a = [[0, 0, 6, 4], [2, 0, 8, 4]]
        b = [[2, 0, 8, 4], [-1, 0, 5, 4]]
        self.assertTrue(overlap(a[0], b[0]))
        self.assertFalse(overlap(a[1], b[1]))
        self.assertEqual(cardinality(a, b), 2)
        self.assertEqual(cardinality(a, []), 0)


if __name__ == "__main__":
    unittest.main()
