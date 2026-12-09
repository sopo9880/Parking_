"""Deterministic pixel and action-sequence tests with known identities."""
import json
from pathlib import Path
import sys
import unittest

import cv2 as cv
import numpy as np

from behavior import Action, Hypotheses, actions, match, pair_support
from fragment import recover
from vision import body_motion

SETTINGS=json.loads(Path(__file__).with_name("protocol.json").read_bytes())


def sequence(rows, lag=0):
    return [Action(t+lag,kind,length) for t,kind,length in rows]


BASE=[(1.,"ACCEL",1.),(3.,"TURN",1.),(5.,"STOP",1.),(7.,"RESUME",2.),
      (9.,"DECEL",1.),(10.,"RETURN",1.)]
PEER=[(1.5,"PEER_AHEAD",.5),(4.,"CLOSING",.5),(5.,"OVERLAP_BEGIN",.5)]
LEFT=("one:1","two:1")
DECOY=("one:1","two:2")


def compared(left, right, left_peer=PEER, right_peer=PEER, shift=0.):
    return match(sequence(left),sequence(right,shift),
                 {"peer_l":sequence(left_peer)},{"peer_r":sequence(right_peer,shift)},SETTINGS)


def textured():
    frame=np.full((110,150),40,np.uint8)
    rng=np.random.default_rng(93)
    frame[36:71,38:83]=rng.integers(45,224,(35,45),dtype=np.uint8)
    return frame, np.array([34.,32.,87.,75.])


def relative_box(x):
    return {"box":np.array([x-5.,0.,x+5.,10.]),"center":np.array([x,5.]),"width":10.,"area":100.}


def scenario(name, info):
    engine=Hypotheses(SETTINGS)
    for t, options in info:
        engine.step(t,options)
    return name,set(engine.accepted)


class Checks(unittest.TestCase):
    def test_same_vehicle_different_projected_motion(self):
        right=[(t,"REVERSAL" if k=="TURN" else k,d) for t,k,d in BASE]
        result=compared(BASE,right,shift=.5)
        self.assertGreaterEqual(len(result["pairs"]),5)
        self.assertGreaterEqual(result["peers"],2)

    def test_turn_and_reverse_from_vectors(self):
        parsed=actions({i/2:(np.array(v),float(np.linalg.norm(v)),0.,0.,.5)
                        for i,v in enumerate([(1,0)]*3+[(0,1)]*4+[(0,-1)]*4)})
        self.assertTrue({"TURN","REVERSAL"}<={a.kind for a in parsed})

    def test_neighbor_pass_and_overlap(self):
        focal={i/2:relative_box(i) for i in range(5)}
        peer={i/2:relative_box(x) for i,x in enumerate((27,18,9,-4,-12))}
        velocity={t:(np.array([1.,0.]),1.) for t in focal}
        kinds={a.kind for a in pair_support(focal,peer,velocity,5,0)}
        self.assertTrue({"CLOSING","ORDER_SWAP","OVERLAP_BEGIN","OVERLAP_END"}<=kinds)

    def test_multiple_vehicles_and_conflict(self):
        row={"score":.9,"last_support":5}
        later={**row,"last_support":8.}
        pair=("one:2","two:3")
        name, got=scenario("convoy",[(5,{LEFT:row,pair:row}),(8,{LEFT:later,pair:later})])
        self.assertEqual(got,{LEFT,pair})
        _,got=scenario(name,[(5,{LEFT:row,DECOY:row}),(8,{LEFT:later,DECOY:later})])
        self.assertFalse(got)

    def test_occlusion_honors_gap_not_invented_steps(self):
        parsed=actions({.5:(np.array([1.,0.]),1.,0.,0.,.5), 2.:(np.array([1.,0.]),1.,0.,0.,1.5)})
        self.assertEqual(parsed,[Action(2.,"RETURN",1.5)])

    def test_camera_refresh_lag(self):
        row=compared(BASE,BASE,shift=1.)
        self.assertEqual(row["lag"],1.)
        self.assertEqual(row["peers"],3)
        self.assertIsNone(compared(BASE,BASE,shift=3.5))

    def test_parked_neighbor_and_coherent_motion_from_pixels(self):
        frame,box=textured()
        matrix=cv.getRotationMatrix2D(tuple((box[:2]+box[2:])/2),7,1.08)
        matrix[:,2]+=(7,3)
        after=cv.warpAffine(frame,matrix,(frame.shape[1],frame.shape[0]))
        shifted=box+np.array([7,3,7,3])
        result,reason=body_motion(frame,after,box,shifted)
        self.assertEqual(reason,"supported")
        np.testing.assert_allclose(result[0],(7,3),atol=1.3)
        self.assertAlmostEqual(result[1],1.08,delta=.10)
        self.assertAlmostEqual(abs(result[2]),7.,delta=3.)
        self.assertIsNone(body_motion(frame,frame,box,box+np.array([9,0,9,0]))[0])

    def test_short_fragment_with_known_pixels(self):
        frame,box=textured()
        after=cv.warpAffine(frame,np.float32([[1,0,8],[0,1,0]]),(150,110))
        target=box+np.array([8,0,8,0])
        boxes={"cam:1":{1.:{"box":box,"width":53}},
               "cam:2":{2.:{"box":target,"width":53}}}
        result=recover(boxes,{"cam:1":{1.:(np.array([.22,0]),.22,0,0,.5)},"cam:2":{}},
                       {"cam:1":1.,"cam:2":2.5},{"cam:1":2.5},lambda _:0,
                       lambda *_:(frame,after,()))
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["available_s"],2.5)

    def test_same_support_repeated_never_confirms_and_no_chain(self):
        row={"score":.9,"last_support":5}
        manager=Hypotheses(SETTINGS)
        manager.step(5,{LEFT:row})
        manager.step(8,{LEFT:row})
        self.assertFalse(manager.accepted)
        manager.step(9,{LEFT:{**row,"last_support":9.}})
        manager.step(10,{("two:1","one:2"):{**row,"last_support":10.}})
        manager.step(13,{("two:1","one:2"):{**row,"last_support":13.}})
        self.assertEqual(set(manager.accepted),{LEFT})


def identity_benchmark():
    """Synthetic identity labels are scenario inputs, independent of candidate scores."""
    scenarios = [
        ("different_angles", {LEFT}, {LEFT:BASE}, {LEFT:PEER}, .5),
        ("turn_reverse", {LEFT}, {LEFT:[(t,"REVERSAL" if k=="TURN" else k,d) for t,k,d in BASE]},
         {LEFT:PEER}, 0),
        ("convoy", {LEFT,("one:2","two:2")}, {LEFT:BASE,("one:2","two:2"):BASE},
         {LEFT:PEER,("one:2","two:2"):PEER}, 0),
        ("similar_crossing", {LEFT}, {LEFT:BASE,DECOY:BASE}, {LEFT:PEER,DECOY:PEER}, 0),
        ("occlusion", {LEFT}, {LEFT:[x for x in BASE if x[1]!="STOP"]}, {LEFT:PEER}, .5),
        ("fragment", {LEFT}, {LEFT:[x for x in BASE if x[0]>=5.]}, {LEFT:PEER}, 0),
        ("refresh_delay", {LEFT}, {LEFT:BASE}, {LEFT:PEER}, 1.),
        ("stationary_id_hop", set(), {DECOY:[(3.,"START",1.)]}, {DECOY:[]}, 0),
        ("unopposed_lookalike_behavior", set(), {DECOY:BASE}, {DECOY:PEER}, 0),
    ]
    totals={mode:{"true_links":0,"false_links":0,"true_pairs":0,"negative_pairs":0}
            for mode in ("C_behavior","D_relative","E_hypotheses")}
    detail={}
    for name,truth,right,peers,lag in scenarios:
        c,d,phases={},{},{}
        for time in (7.5,11.5):
            observed=sequence([x for x in BASE if x[0]<=time])
            latest={}
            for pair,seq in right.items():
                other=[x for x in sequence(seq,lag) if x.t<=time]
                relational=[x for x in sequence(peers[pair],lag) if x.t<=time]
                result=match(observed,other,{"p":sequence(PEER)},{"q":relational},SETTINGS)
                if result:
                    c[pair]=result
                    if result["peers"]>=SETTINGS["relative_minimum_events"]:
                        d[pair]=result
                        latest[pair]=result
            phases[time]=latest
        from behavior import mutual
        _, e=scenario(name,list(phases.items()))
        selected={"C_behavior":mutual({k:v["score"] for k,v in c.items()},.12)[0],
                  "D_relative":mutual({k:v["score"] for k,v in d.items()},.12)[0],
                  "E_hypotheses":e}
        detail[name]={}
        for mode, links in selected.items():
            counts={"true_links":len(links & truth),"false_links":len(links-truth),
                    "true_pairs":len(truth),"negative_pairs":len(right.keys()-truth)}
            detail[name][mode]=counts
            for key,value in counts.items():
                totals[mode][key]+=value
    for row in totals.values():
        row["link_recall"]=row["true_links"]/row["true_pairs"]
        row["negative_pair_merge_rate"]=row["false_links"]/row["negative_pairs"]
    return {"scenario_count":len(scenarios),"totals":totals,"scenarios":detail}


if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    if not result.wasSuccessful():
        sys.exit(1)
    if len(sys.argv)>1:
        output=identity_benchmark()
        output["pixel_and_logic_tests_passed"]=result.testsRun
        Path(sys.argv[1]).write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
