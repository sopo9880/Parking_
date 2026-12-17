"""Synthetic-only tests; neither a camera clip nor model weights are needed."""
import unittest
import numpy as np

from causal import Channel, ThreePanels, boxes, iou, paired
from connections import (aligned, temporal_center, unique_peaks, nominations, edges,
                         components, preserve, for_triple, snapshot)


def row(x=1, score=.84):
    return [x, 1, x+10, 11, score, 2]


class CausalTests(unittest.TestCase):
    def test_shapes_and_domain(self):
        self.assertEqual(boxes([]).shape, (0, 6))
        self.assertEqual(iou(boxes([]), boxes([row()])).shape, (0, 1))
        for bad in (row(score=1.01), row(score=-.03), row(x=np.nan), [0, 1, 1, 1, .3, 2]):
            with self.assertRaises(ValueError):
                boxes([bad])

    def test_one_to_one(self):
        twin = boxes([row(), row(1.2)])
        self.assertEqual(paired(twin, boxes([row()]), .30).tolist(), [True, False])
        self.assertEqual(paired(twin, boxes([]), .30).sum(), 0)
        self.assertEqual(paired(twin, boxes([row(4), row(-4)]), .30).sum(), 2)

    def test_one_hold_then_absent(self):
        q = Channel()
        for t in range(3):
            q.push(t, [row()])
        z = q.push(3, [])
        self.assertEqual((len(z["S"]), len(z["D"]), len(z["H"]), len(z["M"])), (0, 0, 1, 1))
        self.assertEqual(z["held"], 1)
        self.assertEqual(q.push(4, [])["held"], 0)

    def test_motion_is_not_held(self):
        q = Channel()
        for t in range(3):
            q.push(t, [row(2*t)])
        self.assertEqual(q.push(3, [])["held"], 0)

    def test_occupied_neighbour_is_not_duplicated(self):
        q = Channel()
        for t in range(3):
            q.push(t, [row()])
        self.assertEqual(q.push(3, [row(5)])["held"], 0)

    def test_warmup_and_confirm_low_confidence(self):
        q = Channel()
        self.assertEqual(q.push(0, [row(score=.3)])["dropped"], 0)
        q.push(1, [])
        z = q.push(2, [row(30, .49), row(50, .50), row(score=.25)])
        self.assertEqual(z["dropped"], 1)
        self.assertEqual(q.push(3, [row(30, .27)])["dropped"], 0)
        with self.assertRaises(ValueError):
            q.push(3, [])

    def test_held_cannot_confirm(self):
        q = Channel()
        for t in range(3):
            q.push(t, [row()])
        q.push(3, [])
        q.push(4, [])
        self.assertEqual(q.push(5, [row(score=.4)])["dropped"], 1)

    def test_non_grid_is_not_evidence(self):
        q = Channel()
        for t in range(3):
            q.push(t, [row()])
        q.push(2.5, [row(22)], False)
        z = q.push(3, [row(22, .3)])
        self.assertEqual((z["dropped"], z["held"]), (1, 1))

    def test_no_sum_no_crossfeed(self):
        q = ThreePanels()
        for t in range(3):
            q.push(t, [[row()], [], []])
        info = q.push(3, [[], [row(score=.39)], []])
        self.assertEqual(info["visible_panel_counts"], [1, 0, 0])
        for k in ("unique_vehicles", "facility_total", "ground_positions"):
            self.assertIsNone(info[k])
        with self.assertRaises(ValueError):
            q.push(4, [[], []])
        with self.assertRaises(ValueError):
            q.push(4, [[], [], [row(score=4)]])
        q.push(4, [[], [], []])


class JoinTests(unittest.TestCase):
    def test_alignment_uses_image_once(self):
        self.assertEqual(list(aligned([0, 4, 10, 21], [3, 5, 40])), [(4, 3), (0, 5)])
        self.assertEqual(list(aligned([0], [6])), [])

    def test_constancy_is_not_support(self):
        a = np.array([[1, 1, 0], [1, 0, 1]] * 6)
        r = temporal_center(a, np.zeros(len(a)))
        self.assertTrue(np.allclose(r[:, 0], 0.))
        self.assertTrue(np.allclose(r[:, 1], -r[:, 2]))
        self.assertTrue(np.allclose(temporal_center(a, np.arange(len(a))), 0.))

    def test_unique_in_both_axes(self):
        self.assertEqual(unique_peaks(np.array([[1., 0.], [1., 0.]])).sum(), 0)
        self.assertEqual(unique_peaks(np.eye(3)).sum(), 3)
        self.assertEqual(unique_peaks(np.zeros((0, 2))).shape, (0, 2))

    def test_chain_not_a_match(self):
        x, y, z = (1, 0), (2, 0), (3, 0)
        keep = {(x, y)}
        self.assertEqual(preserve(keep, {(y, z)}), keep)
        self.assertEqual(preserve(set(), {(x, y), (y, z)}), set())
        trio = {(x, y), (y, z), (x, z)}
        self.assertEqual(preserve(keep, trio - keep), trio)
        self.assertEqual(snapshot({x, y, z}, trio), [(x, y, z)])
        self.assertEqual(snapshot({x, z}, keep), [(x,), (z,)])
        with self.assertRaises(ValueError):
            snapshot({x, y, z}, {(x, y), (y, z)})

    def test_collision_keeps_original_only(self):
        x, y, z = (1, 0), (2, 0), (2, 1)
        keep = {(x, y)}
        self.assertEqual(preserve(keep, {(x, z)}), keep)
        self.assertEqual(edges([(y, x), (x, y)]), keep)
        with self.assertRaises(ValueError):
            list(components([x], [(x, x)]))

    def test_split_support(self):
        rng = np.random.default_rng(234)
        days = list(range(15))
        d = {day: {t: (rng.binomial(1, .5, 8), rng.normal(size=8)) for t in range(10)}
             for day in days}
        r, counts = nominations(d, d, days)
        self.assertEqual(counts, [70, 80])
        self.assertEqual(r["B"], {(i, i) for i in range(8)})
        self.assertEqual(r["Y"], r["B"])
        self.assertNotEqual(r["N"], r["B"])
        small = {day: {0: d[day][0]} for day in days}
        self.assertFalse(any(nominations(small, small, days)[0].values()))
        with self.assertRaises(ValueError):
            nominations(d, d, days[:-1])

    def test_view_order(self):
        p = {(a, b): {k: {(0, 0)} for k in "OYNB"} for a, b in [(1, 2), (2, 3), (1, 3)]}
        self.assertEqual(for_triple([1, 2, 3], p, set()), for_triple([3, 1, 2], p, set()))
        with self.assertRaises(ValueError):
            for_triple([2, 2, 3], p, set())


if __name__ == "__main__":
    unittest.main()
