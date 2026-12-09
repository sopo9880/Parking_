"""Validate packet causality, observation-only initialization and reversible deltas."""
import unittest

import numpy as np

from packet_engine import Recorder,packet_clock,read
from run_local import HERE

CFG=read(HERE/"protocol.json")


class RecorderTests(unittest.TestCase):
    def test_packet_contract(self):
        schedule=list(packet_clock())
        self.assertEqual(len(schedule),247)
        self.assertEqual(sum(len(frames) for _,frames in schedule),739)
        self.assertEqual(schedule[36],(180,[176,178,180]))
        self.assertTrue(all(t<=end for end,seq in schedule for t in seq))

    def test_snapshot_does_not_count_new_detections(self):
        runner=Recorder(CFG)
        row=np.array([[70.,60.,120.,90.,.8,2.]])
        pixels=np.zeros((122,216),np.uint8)
        runner.packet(0,[(0,[(row,pixels,None)]*3)])
        self.assertEqual(runner.s["snapshots"][0]["estimated_count"],18)
        self.assertEqual(runner.s["ledger"],[])
        with self.assertRaises(ValueError):
            runner.packet(5,[(6,[])])

    def test_identifier_cannot_increment_twice_and_return_corrects_once(self):
        runner=Recorder(CFG)
        runner.ledger("local",1,5,3,"NEW_INWARD_MOTION")
        runner.ledger("local",1,10,8,"NEW_INWARD_MOTION")
        runner.ledger("local",-1,20,15,"LOST_OUTWARD_HYPOTHESIS")
        runner.s["events"]["return"]={"first":23}
        runner.retract_loss("local",25,"return")
        runner.retract_loss("local",30,"return")
        self.assertEqual([(r["t"],r["delta"]) for r in runner.s["ledger"]],[(5,1),(20,-1),(25,1)])
        self.assertEqual(runner.s["correction_count"],1)


if __name__=="__main__":
    unittest.main()
