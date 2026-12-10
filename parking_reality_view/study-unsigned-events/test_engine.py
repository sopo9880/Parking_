"""Regression checks for causal and reversible publication."""
from types import SimpleNamespace
import unittest

from engine import Episodes, correction_kind, publish


class CausalLedgerTest(unittest.TestCase):
    def test_late_link_and_subsequent_observation_are_distinct(self):
        self.assertEqual(correction_kind(151.4,155),"LATE_LINK_OF_PRE_DECISION_OBSERVATIONS")
        self.assertEqual(correction_kind(156.0,155),"POST_DECISION_OBSERVATION")

    def test_no_future_observation_can_be_published(self):
        ledger=[]
        with self.assertRaises(ValueError):
            publish(ledger,"track",10,-1,"movement",10.1)
        self.assertEqual(ledger,[])

    def test_unique_reappearance_reverses_only_at_current_time(self):
        engine=object.__new__(Episodes)
        old=[0,0,40,40,.9,2]
        paths={"initial":[(1,old),(2,old)],"later":[(1,old),(2,old),(6,old),(7,old)]}
        engine.src=SimpleNamespace(prefix=lambda k,t:[r for r in paths[k] if r[0]<=t])
        engine.catalog={"initial":{"camera":"cam","available":3},"later":{"camera":"cam","available":8}}
        engine.cfg={"shared_boxes":2}
        engine.state={"I":[]}
        ledger=engine.state["I"]
        publish(ledger,"initial",5,-1,"local loss",2,track_last=2)
        engine.corrections(10,{"later":{}},{"later":{"last":7}})
        engine.corrections(15,{"later":{}},{"later":{"last":7}})
        self.assertEqual([(r["t"],r["delta"]) for r in ledger],[(5,-1),(10,1)])
        self.assertEqual(ledger[-1]["reason"],"POST_DECISION_OBSERVATION")


if __name__=="__main__":
    unittest.main()
