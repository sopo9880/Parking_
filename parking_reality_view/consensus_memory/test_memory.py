"""Synthetic mechanics only, no private files or model installation needed."""
import unittest
import numpy as np
from memory import Panel, hits, boxes, parent_mask

BIG = [0, 0, 100, 50, .8, 0]
LEFT = [1, 1, 52, 49, .7, 0]
RIGHT = [60, 3, 95, 45, .6, 0]
PAIR = ([BIG], [LEFT, RIGHT], [LEFT, RIGHT])
SINGLE = ([BIG], [LEFT, RIGHT], [LEFT])
GAP = ([BIG], [LEFT], [LEFT])


def active():
    p = Panel()
    for t in range(4):
        p.push(t, *PAIR)
    return p


class Mechanics(unittest.TestCase):
    def test_threshold(self):
        p = Panel()
        for t in range(4):
            arms, f = p.push(t, *PAIR)
            self.assertEqual(len(arms["N"]), 2)
            self.assertEqual(len(arms["H"]), 1 + int(t == 3))
            self.assertEqual(f["q"].tolist(), [int(t == 3), 0, 0])

    def test_witness_and_hold(self):
        p = active()
        for t, scale in ((4, SINGLE), (5, GAP)):
            arms, f = p.push(t, *scale)
            self.assertEqual(len(arms["H"]), 2)
            self.assertEqual(len(arms["F"]), 2 if t == 4 else 1)
            self.assertEqual(f["h"].tolist(), [0, int(t == 4), int(t == 5)])
        for t in range(6, 14):
            self.assertEqual(len(p.push(t, *GAP)[0]["H"]), 2 if t <= 12 else 1)
        self.assertEqual(len(p.push(14, *SINGLE)[0]["H"]), 1)

    def test_hard_timeout(self):
        p = active()
        for t in range(4, 45):
            self.assertEqual(len(p.push(t, *SINGLE)[0]["Q"]), 2 if t <= 43 else 1)

    def test_no_parent(self):
        self.assertFalse(parent_mask(boxes([RIGHT]), boxes([BIG, RIGHT]))[0])
        p = active()
        self.assertEqual(len(p.push(4, [], [], [])[0]["H"]), 0)
        self.assertEqual(len(p.push(5, [RIGHT], [], [])[0]["H"]), 1)

    def test_window(self):
        for last in [20, 21]:
            p = Panel()
            for t in range(last + 1):
                out = p.push(t, *(PAIR if t in (0, 5, 10, last) else GAP))[0]
            self.assertEqual(len(out["Q"]), 1 + int(last == 20))

    def test_non_recursive(self):
        p = Panel()
        for t in range(6):
            p.push(t, [BIG], [], [])
        for t in range(6, 10):
            arm, f = p.push(t, [], [BIG], [])
            self.assertEqual(len(arm["D"]), int(t == 6))
            self.assertEqual(f["fill"], int(t == 6))

    def test_isolation(self):
        p = active()
        p.push(3.5, *PAIR, record=False)
        p.push(3.5, *GAP, record=False)
        self.assertEqual(len(p.tracks[0].log), 4)
        self.assertEqual(len(Panel().push(4, *SINGLE)[0]["Q"]), 1)
        self.assertEqual(len(p.push(6, *SINGLE)[0]["Q"]), 1)

    def test_drops(self):
        p = Panel()
        for t in [0, 1]:
            p.push(t, [], [], [])
        low = [*RIGHT[:4], .30, 0]
        self.assertEqual(len(p.push(2, [low], [], [])[0]["D"]), 0)
        self.assertEqual(len(p.push(3, [low], [], [])[0]["D"]), 1)

    def test_bad_input(self):
        p = active()
        with self.assertRaises(ValueError):
            p.push(3, *GAP)
        with self.assertRaises(ValueError):
            p.push(4, [[1, 0, 0, 0, .4, 0]], [], [])
        self.assertEqual(len(p.push(4, *GAP)[0]["Q"]), 2)

    def test_one_to_one(self):
        self.assertEqual(hits(boxes([RIGHT, RIGHT]), boxes([RIGHT]), .45).sum(), 1)


if __name__ == "__main__":
    unittest.main()
