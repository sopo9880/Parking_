
import json
import unittest

from manager import EventManager


def observation(camera, first, last, **changes):
    return {"camera":camera,"local_track":first,"first":first,"last":last,"origin_zone":"E",
            "zone":"A","aisle":True,"inward":True,"outward":False,"reason":None,"xy":[100,100],
            "start_xy":[100,100],"width":80,"start_width":80,"class":2,"appearance":[.4,.6],
            "speeds":{},**changes} if not changes else {
        **observation(camera,first,last),**changes}


def speed():
    return {str(i):s for i,s in enumerate([.15,.60,.85,.4,.1,.38,.65,.7,.2,.11])}


class TestLedger(unittest.TestCase):
    def test_simultaneous_duplicate_mints_one_visible_count(self):
        m=EventManager()
        m.step(0,{"a":observation("a",0,0),"b":observation("b",0,0)})
        self.assertEqual(m.counts(0),[20,18])
        m.step(5,{"a":observation("a",0,5,speeds=speed()),"b":observation("b",0,5,speeds=speed())})
        self.assertEqual(m.counts(5),[19,18])
        self.assertEqual(m.counts(20),[19,19])
        self.assertEqual([r["reversed_s"] for r in m.data["ledger"]],[None,5])

    def test_other_camera_continues_and_no_loss_is_proposed(self):
        m=EventManager()
        m.step(5,{"a":observation("a",0,5,speeds=speed()),"b":observation("b",0,5,speeds=speed())})
        m.step(9,{"a":observation("a",0,5,outward=True,reason="LOST",speeds=speed()),
                  "b":observation("b",0,9)})
        self.assertFalse(any(r["delta"]<0 for r in m.data["ledger"]))
        self.assertEqual(m.counts(9)[0],19)

    def test_corroborated_return_reverses_loss_when_it_is_observed(self):
        m=EventManager()
        m.step(5,{"a":observation("a",0,5,origin_zone="P",inward=False,outward=True)})
        m.step(8,{"a":observation("a",0,5,origin_zone="P",inward=False,outward=True,reason="LOST")})
        self.assertEqual(m.counts(8),[17,18])
        m.step(10,{"b":observation("a",9,10,start_xy=[103,100])})
        self.assertEqual(m.counts(10),[18,18])
        self.assertEqual(m.data["ledger"][0]["reversed_s"],10)
        self.assertEqual(m.counts(8),[17,18])
        self.assertIn("RETURNED", [s["state"] for s in m.data["states"]])

    def test_occlusion_without_outward_direction_maintains_count(self):
        m=EventManager()
        m.step(0,{"a":observation("a",0,0,origin_zone="P",inward=False)})
        m.step(1,{})
        m.step(3,{"a":observation("a",0,0,origin_zone="P",inward=False,reason="LOST")})
        self.assertEqual(m.counts(3),[18,18])
        self.assertEqual([event["state"] for event in m.data["states"]][-2:],["OCCLUDED","UNKNOWN"])

    def test_internal_relocation_finishes_parked_without_count(self):
        m=EventManager()
        m.step(0,{"a":observation("a",0,0,origin_zone="P",inward=False)})
        m.step(10,{"a":observation("a",0,10,origin_zone="P",inward=False,zone="P",reason="STILL")})
        self.assertEqual(m.counts(10),[18,18])
        self.assertEqual(m.data["states"][-1]["state"],"PARKED")
        self.assertFalse(m.data["tracks"])

    def test_equal_competing_cross_camera_candidates_remain_unmerged(self):
        m=EventManager()
        m.step(5,{key:observation(camera,0,5,speeds=speed()) for key,camera in
                  (("a","a"),("b","b"),("c","b"))})
        self.assertEqual(len(m.data["groups"]),3)
        self.assertFalse(m.data["links"])
        self.assertEqual(len(m.data["candidates"]),3)

    def test_checkpoint_restores_active_links_pending_and_corrected_ledger(self):
        m=EventManager()
        m.step(0,{"a":observation("a",0,0),"b":observation("b",0,0)})
        m.step(5,{"a":observation("a",0,5,speeds=speed()),"b":observation("b",0,5,speeds=speed())})
        resumed=EventManager(json.loads(json.dumps(m.data)))
        for engine in (m,resumed):
            engine.step(7,{})
            engine.step(9,{"a":observation("a",0,5,reason="LOST"),
                           "b":observation("b",0,5,outward=True,reason="LOST")})
        self.assertEqual(resumed.data,m.data)
        self.assertEqual(resumed.counts(27),m.counts(27))
        with self.assertRaises(ValueError):
            resumed.step(9,{})


if __name__=="__main__":
    unittest.main(verbosity=2)
