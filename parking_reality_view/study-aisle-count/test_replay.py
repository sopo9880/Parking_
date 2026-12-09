import unittest

import numpy as np

from replay import classify
from zones import DIMS, LABELS


def box(x):
    return [x - 14, 180, x + 14, 221, .9, 2]


def example(positions, reason, original=0, decision=16):
    path = [(original + i * .5, box(x)) for i, x in enumerate(positions)]
    return {"path":path, "first_s":path[0][0], "last_s":path[-1][0],
            "decision_s":decision, "reason":reason}


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.full(DIMS, LABELS.index("A"), np.uint8)
        self.mask[:,:15] = LABELS.index("E")
        self.mask[:,40:65] = LABELS.index("P")

    def test_approach_parking_estimate_uses_decision_time(self):
        vehicle = example([30,50,70,90,110,150,187,220,222], "STILL")
        self.assertEqual(classify(vehicle,self.mask), ("EAP","PENDING",16))

    def test_exit_wait_and_recording_end(self):
        vehicle = example([222,185,150,115,85,65,45,28], "LOST", decision=6)
        self.assertEqual(classify(vehicle,self.mask), ("PAE","PENDING",23.5))
        early_end = example([222,185,150,115,85,65,45,28], "LOST", original=1220, decision=1226)
        self.assertEqual(classify(early_end,self.mask), ("PAE","FOLLOW_UP_CENSORED",None))

    def test_relocation_is_zero(self):
        vehicle = example([210,169,158,140,110,140,160,190,220], "STILL")
        self.assertEqual(classify(vehicle,self.mask), ("PAP","NO_COUNT_TRANSITION",None))

    def test_occlusion_without_connector_is_unknown(self):
        vehicle = example([222,185,150,115,85,65,90,90], "LOST")
        self.assertEqual(classify(vehicle,self.mask), ("PAU","NO_COUNT_TRANSITION",None))


if __name__ == "__main__":
    unittest.main()
