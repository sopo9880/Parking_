"""Synthetic corroboration and label accounting cases. No predictions or model calls."""
import unittest
from cm_diagnostic import boxes, links, target_evidence
from test_memory import BIG, RIGHT, LEFT


class SeparateWitness(unittest.TestCase):
    def test_two_required(self):
        parent, child = boxes([BIG]), boxes([RIGHT])
        for w in ([], [BIG], [RIGHT], [LEFT]):
            self.assertFalse(links(parent, child, boxes(w)).any())
        self.assertTrue(links(parent, child, boxes([BIG, RIGHT])).all())

    def test_not_twice(self):
        keep = links(boxes([BIG]), boxes([RIGHT, RIGHT]), boxes([BIG, RIGHT]))
        self.assertEqual(keep.sum(), 1)

    def test_target_partition(self):
        s = target_evidence(boxes([BIG]), boxes([RIGHT, LEFT]), boxes([BIG, RIGHT]))
        self.assertEqual(s["total"], 2)
        self.assertEqual(s["additional"], 1)
        self.assertEqual(s["both_supported"], 1)
        self.assertEqual(s["no_hit"]+s["overlaps_claimed"], 1)

    def test_no_owner(self):
        self.assertFalse(links(boxes([LEFT]), boxes([RIGHT]), boxes([LEFT, RIGHT])).any())


if __name__ == "__main__":
    unittest.main()
