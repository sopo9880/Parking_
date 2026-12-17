"""Synthetic checks. No local caches, camera identities, model files, or network required."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion import boxes, add, pairs, conflict, match, static, View, ThreeCameras
from companion import cover, companion, arms


def rect(x=0, y=0, w=20, h=20, s=.8):
    return [x, y, x+w, y+h, s, 2]


def panel(x=0):
    return [rect(x)]


class Geometry(unittest.TestCase):
    def test_fail_invalid(self):
        for raw in (panel(float("nan")), [rect(w=0)], [rect(h=-1)], [rect(s=1.01)]):
            with self.assertRaises(ValueError):
                boxes(raw)

    def test_empty(self):
        a = boxes([])
        self.assertEqual(a.shape, (0, 6))
        self.assertEqual(len(match(a, a)[0]), 0)
        self.assertTrue(all(len(v) == 0 for v in static([], [], []).values()))

    def test_prefer_cardinality(self):
        # A1 can match both; A2 can only take B1. A1-B1 alone would score 1.
        a = boxes([rect(0), rect(-6)])
        b = boxes([rect(0), rect(6)])
        i, j = match(a, b)
        self.assertEqual(dict(zip(i, j)), {0: 1, 1: 0})

    def test_equal_threshold(self):
        a = boxes([rect(w=10)])
        b = boxes([rect(w=20)])
        self.assertEqual(len(match(a, b, .5)[0]), 1)
        self.assertEqual(len(match(a, b, .501)[0]), 0)

    def test_no_reuse(self):
        self.assertEqual(len(pairs(boxes(panel()), boxes([rect(-1), rect(1)]))), 1)

    def test_small_inside_large(self):
        a = boxes([rect(w=100, h=100)])
        b = boxes(panel(5))
        self.assertTrue(conflict(a, b)[0, 0])
        self.assertTrue(conflict(b, a)[0, 0])
        self.assertEqual(len(add(a, b)), 1)

    def test_priority(self):
        a = boxes([rect(0)])
        b = boxes([rect(30, s=.3), rect(31, s=.8), rect(1, s=.99)])
        np.testing.assert_array_equal(add(a, b), boxes([rect(0), rect(31)]))

    def test_mean(self):
        paired = pairs(boxes([rect(1, s=.8)]), boxes([rect(5, s=.6)]))
        np.testing.assert_allclose(paired[0], rect(3, s=.6))

    def test_different_location_not_added(self):
        self.assertEqual(len(static([], panel(), panel(30))["J"]), 0)


class Causal(unittest.TestCase):
    def test_two_witnesses(self):
        v = View()
        v.push(0, [], [], panel(), panel())
        self.assertFalse(len(v.push(1, [], [], panel(), [])["T"]))
        v.push(2, [], [], panel(), panel())
        now = v.push(3, [], [], [], panel())
        self.assertEqual((len(now["J"]), len(now["T"])), (0, 1))
        self.assertFalse(len(v.push(4, [], [], panel(), [])["T"]))

    def test_no_current_no_count(self):
        v = View()
        for t in range(3):
            v.push(t, [], [], panel(), panel())
        self.assertFalse(len(v.push(3, [], [], [], [])["T"]))

    def test_no_feedback(self):
        v = View()
        for t in range(2):
            v.push(t, [], [], panel(), panel())
        got = [len(v.push(t, [], [], panel(), [])["T"]) for t in range(2, 6)]
        self.assertEqual(got, [1, 1, 0, 0])

    def test_query_excluded(self):
        v = View()
        v.push(1, [], [], panel(), panel())
        v.push(2, [], [], panel(), panel(), record=False)
        self.assertFalse(len(v.push(3, [], [], panel(), [])["T"]))

    def test_wrong_timestamp(self):
        v = View()
        v.push(.5, [], [], [], [])
        with self.assertRaises(ValueError):
            v.push(.5, [], [], [], [])

    def test_weak_now(self):
        v = View()
        for t in (0, 1):
            v.push(t, [], [], [], [])
        result = v.push(2, [], [rect(s=.4)], [], [])
        self.assertEqual((len(result["T"]), len(result["G"])), (1, 0))

    def test_never_transfer(self):
        group = ThreeCameras()
        blank = ([], [], [], [])
        for t in range(2):
            group.push(t, [([], [], panel(), panel()), blank, blank])
        out = group.push(2, [([], [], panel(), [])]*3)
        self.assertEqual(out["counts"], [1, 0, 0])
        self.assertIsNone(out["facility_count"])
        self.assertIsNone(out["unique_cars"])
        self.assertIsNone(out["world_coordinates"])

    def test_validate_before_advancing(self):
        g = ThreeCameras()
        with self.assertRaises(ValueError):
            g.push(0, [([], [], [], [])]*2)
        with self.assertRaises(ValueError):
            g.push(0, [([], [], [], [])]*2 + [([], [], [], [rect(w=0)])])
        self.assertEqual(g.push(0, [([], [], [], [])]*3)["counts"], [0, 0, 0])


class Additional(unittest.TestCase):
    def test_nested_needs_second_box(self):
        base = boxes([rect(w=50, h=50)])
        child = boxes([rect(10, 10)])
        double = np.vstack((base, child))
        self.assertFalse(len(companion(base, child, child)))
        result = arms(base, double, double, base, double, double)
        self.assertEqual([len(result[k]) for k in ("N", "L", "W")], [2, 2, 1])
        self.assertEqual(len(arms(base, double, double, double, double, double)["W"]), 2)

    def test_same_location(self):
        base = boxes(panel())
        twins = boxes([rect(), rect(2)])
        self.assertFalse(len(companion(base, twins, twins)))

    def test_mutual_links(self):
        a, b, c, d = (1, 2), (2, 4), (1, 5), (3, 7)
        self.assertEqual(cover({a}, {b, c}, {(a, b)}), {a})
        self.assertEqual(cover({a}, {b, c}, {(a, b), (c, d)}), {a, c})
        self.assertEqual(cover(set(), {b, c}, set()), set())


class ReviewBoundaries(unittest.TestCase):
    def setUp(self):
        from ambiguity import Review
        self.review = Review()
        self.parent = boxes([rect(w=50, h=50)])
        self.both = boxes([rect(w=50, h=50), rect(10, 10)])
        self.empty = boxes([])

    def test_three_different_ticks(self):
        actual = [self.review.push(t, self.parent, self.both, self.both) for t in range(3)]
        self.assertEqual(actual, [(0, 0), (0, 0), (1, 1)])
        self.assertEqual(self.review.push(3, self.parent, self.empty, self.empty), (1, 0))

    def test_do_not_alert_on_an_empty_frame(self):
        for t in range(3):
            self.review.push(t, self.parent, self.both, self.both)
        self.assertEqual(self.review.push(3, self.empty, self.both, self.both), (0, 0))

    def test_evidence_expires(self):
        for t in range(3):
            self.review.push(t, self.parent, self.both, self.both)
        for t in range(3, 21):
            self.assertEqual(self.review.push(t, self.parent, self.empty, self.empty), (1, 0))
        self.assertEqual(self.review.push(21, self.parent, self.empty, self.empty), (0, 0))

    def test_missing_tick_is_not_silent(self):
        self.review.push(0, self.parent, self.both, self.both)
        with self.assertRaises(ValueError):
            self.review.push(2, self.parent, self.both, self.both)

    def test_no_cross_parent_carry(self):
        for t in range(3):
            self.review.push(t, self.parent, self.both, self.both)
        other = boxes([rect(100, w=50, h=50)])
        self.assertEqual(self.review.push(3, other, self.both, self.both), (0, 0))


if __name__ == "__main__":
    unittest.main()
