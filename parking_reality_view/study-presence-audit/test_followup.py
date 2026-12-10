"""A debit needs new outward observations, and cannot be triggered by elapsed time."""
import unittest

from followup import Followup


def points(*positions):
    return [(i/2,[x,100.,min(x+48.,864.),135.,.9,2]) for i,x in enumerate(positions)]


class FollowupTests(unittest.TestCase):
    def setUp(self):
        self.engine=Followup({"frame_edge_margin_px":2})
        self.engine.aliases["old"]="presence"
        self.engine.accepted.add("presence")
        self.engine.last_delta["presence"]=1
        self.engine.ledger=[{"txn":1,"episode":"old","presence":"presence","delta":1,"t":5}]
        subject=points(706,724,742,759)
        self.events={"old":({"camera":"view","path":subject,"last_detection":1.5},"LOST")}
        self.graph={"camera":"view","reason":"LOST","available_s":8.,
                    "path":points(706,724,742,759,793,820,839)}

    def test_new_observations_reaching_edge_allow_one_debit(self):
        self.engine.inspect(10,"released",self.graph,self.events,set())
        self.engine.inspect(15,"repeated",self.graph,self.events,set())
        self.assertEqual([(r["t"],r["delta"]) for r in self.engine.ledger],[(5,1),(10,-1)])

    def test_long_wait_cannot_replace_two_additional_observations(self):
        self.graph["path"]=self.graph["path"][:4]
        self.engine.inspect(600,"short",self.graph,self.events,set())
        self.assertEqual(len(self.engine.ledger),1)
        self.assertEqual(self.engine.followup[-1]["reason"],"INSUFFICIENT_ADDITIONAL_OBSERVATIONS")

    def test_later_observation_or_cross_hypothesis_blocks_debit(self):
        self.engine.inspect(10,"one",self.graph,self.events,{"old"})
        self.events["old"][0]["last_detection"]=5.
        self.engine.inspect(10,"two",self.graph,self.events,set())
        self.assertEqual(len(self.engine.ledger),1)
        self.assertEqual([r["reason"] for r in self.engine.followup],
                         ["CROSS_CAMERA_CONTINUATION_UNRESOLVED","LATER_DETECTOR_OBSERVATION"])


if __name__=="__main__":
    unittest.main()
