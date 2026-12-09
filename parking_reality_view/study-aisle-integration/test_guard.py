import unittest

import numpy as np

from run_compare import StationaryVeto, Tracker
from motion import Episode


def box(x):
    return [x-35,160,x+35,200,.85,2]


class StationaryGuardTest(unittest.TestCase):
    def test_existing_neighbor_is_rejected_then_expires(self):
        guard = StationaryVeto()
        neighbor = np.array([box(228)], np.float32)
        guard.observe(0., neighbor)
        guard.observe(.5, neighbor)
        moving = box(193)
        episode = Episode(1, [(1.,box(120)),(1.8,moving)],"A",1.8,np.array(moving),np.array(moving),"flow")
        self.assertEqual(guard.filter(2.,[episode],neighbor,{0:0}),{})
        self.assertEqual(guard.filter(4.51,[episode],neighbor,{0:0}),{0:0})
        self.assertFalse(guard.snapshots)

    def test_path_already_observing_same_vehicle_is_not_separate(self):
        guard = StationaryVeto()
        candidate = np.array([box(180)], np.float32)
        guard.observe(1., candidate)
        guard.observe(1.5, candidate)
        seen = box(180)
        episode = Episode(1, [(1.,seen),(1.5,seen)],"A",1.,np.array(seen),np.array(seen),"flow",True)
        self.assertEqual(guard.filter(2.,[episode],candidate,{0:0}),{0:0})

    def test_static_boxes_do_not_open_ids(self):
        tr = Tracker(2, association_guard=StationaryVeto())
        frame = np.zeros((122,216),np.uint8)
        for i in range(15):
            tr.step(i/2,[box(180)],frame)
        tr.finish(7)
        self.assertFalse(tr.active)
        self.assertEqual(tr.allocated,0)
        self.assertFalse(tr.finished)


if __name__ == "__main__":
    unittest.main()
