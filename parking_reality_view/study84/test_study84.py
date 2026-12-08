"""Deterministic checks for past-only snapshots, evidence and visualization separation."""
import unittest
import numpy as np
from learner84 import MapLearner
from media84 import current_asset,geometry_for_render,model
from replay84 import Evidence


def feed(t,identity="one",x=140,empty=False):
    return {"input":[] if empty else [{"id":identity,"class":2,"confidence":.9,"box":[x-15,100,x+15,130]}]}


class Study84Tests(unittest.TestCase):
    def test_one_persistent_track_cannot_support_parking(self):
        lm=MapLearner()
        for t in range(200):
            lm.step(t,feed(t),[])
        park=[x for x in lm.snapshot()["elements"] if x["type"]=="PARK"]
        self.assertEqual(len(park),1)
        self.assertEqual(park[0]["state"],"CANDIDATE")
        self.assertEqual(park[0]["distinct_evidence_events"],1)

    def test_subsequent_track_yields_repeat_evidence(self):
        lm=MapLearner()
        for t in range(200):
            lm.step(t,feed(t,identity="one" if t<95 else "two"),[])
        park=[x for x in lm.snapshot()["elements"] if x["type"]=="PARK"]
        self.assertEqual(park[0]["state"],"SUPPORTED")
        self.assertEqual(park[0]["distinct_evidence_events"],2)

    def test_frozen_anchor_and_prefix(self):
        lm=MapLearner()
        for t in range(400):
            lm.step(t,feed(t,identity=str(t//100),x=140+t//100),[])
        first=next(x["center"] for x in lm.journal if x["to"]=="STABLE")
        old=lm.snapshot()
        for t in range(400,900):
            lm.step(t,feed(t,empty=True),[])
        park=[x for x in lm.snapshot()["elements"] if x["type"]=="PARK"]
        self.assertEqual(park[0]["center"],first)
        self.assertEqual(park[0]["state"],"STABLE")
        assets=[model(old),model(lm.snapshot())]
        self.assertEqual(current_asset(assets,405)["window"][1],399)
        with self.assertRaises(ValueError):
            lm.step(400,feed(400),[])

    def test_clear_patch_has_cover_veto(self):
        ev=Evidence()
        im=np.full((270,480,3),80,np.uint8)
        box=[100,100,140,130]
        for _ in range(10):
            ev.begin(im,[]);ev.finish()
        occupied=np.full((30,40),180,np.uint8)
        ev.begin(im,[{"box":box}])
        self.assertIsNone(ev.clear_score(box,occupied))
        ev.begin(im,[])
        self.assertIsNotNone(ev.clear_score(box,occupied))

    def test_render_is_readonly_and_never_blends_a_jump(self):
        prev={"id":1,"contact":[100,100],"box":[80,80,120,100],"motion":"PARKED","velocity_px_s":[0,0]}
        now={**prev,"contact":[106,102]}
        tracks={}
        geometry_for_render({"observed":[prev]},1,tracks)
        display=geometry_for_render({"observed":[now]},2,tracks)["observed"][0]
        self.assertEqual(now["contact"],[106,102])
        self.assertLess(display["contact"][0],106)
        outlier={**now,"contact":[260,130]}
        self.assertEqual(geometry_for_render({"observed":[outlier]},3,tracks)["observed"][0]["contact"],[260,130])


if __name__=="__main__":
    unittest.main()
