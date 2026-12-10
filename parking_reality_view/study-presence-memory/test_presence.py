"""Check presence continuity, conservative separation and reversible transaction clocks."""
import unittest

from observe import shared
from presence import Presence


class PresenceTests(unittest.TestCase):
    def setUp(self):
        self.counter=Presence({"stationary_support_s":2.0},True)
        self.links=[{"t":t,"competing":False} for t in range(10)]

    def evidence(self,start,stationary=3):
        return {"chain":"local","motion_first":start,"before_motion_stationary_s":stationary,
                "initial_chain":False,"last_detection":start,"camera":"test"}

    def test_stationary_restart_reuses_presence_and_suppresses_repeat_increase(self):
        p=self.counter
        p.observe("one",self.evidence(2),self.links,5)
        p.proposal({"candidate":"one","episode":"one","delta":1,"t":5,"reason":"tentative"})
        p.observe("two",self.evidence(7),self.links,10)
        p.proposal({"candidate":"two","episode":"two","delta":1,"t":10,"reason":"tentative"})
        self.assertEqual(p.aliases["one"],p.aliases["two"])
        self.assertEqual(len(p.ledger),1)

    def test_competing_links_keep_separate_presence_records(self):
        p=self.counter
        p.observe("one",self.evidence(2),self.links,5)
        self.links[4]["competing"]=True
        p.observe("two",self.evidence(7),self.links,10)
        self.assertNotEqual(p.aliases["one"],p.aliases["two"])

    def test_reversal_waits_for_graph_availability_and_is_applied_once(self):
        p=self.counter
        p.observe("one",self.evidence(2),self.links,5)
        p.proposal({"candidate":"one","episode":"one","delta":-1,"t":5,"reason":"local end"})
        event=p.ledger[0]
        graph={"available_s":8}
        p.reverse(event,7,graph,"strong witness",6,"CONTINUOUS_STATIONARY_SUPPORT")
        self.assertEqual(len(p.ledger),1)
        p.reverse(event,10,graph,"strong witness",6,"CONTINUOUS_STATIONARY_SUPPORT")
        p.reverse(event,15,graph,"strong witness",6,"CONTINUOUS_STATIONARY_SUPPORT")
        self.assertEqual([(r["t"],r["delta"]) for r in p.ledger],[(5,-1),(10,1)])


if __name__=="__main__":
    unittest.main()
